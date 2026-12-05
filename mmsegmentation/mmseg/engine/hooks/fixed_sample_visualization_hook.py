"""Render the same labeled samples periodically without changing training state."""
import copy
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from PIL import Image
from mmengine.dataset import Compose, pseudo_collate
from mmengine.dist import master_only
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.visualization.vis_backend import TensorboardVisBackend

from mmseg.datasets.solar import LoadSolarAnnotations, LoadSolarImage, read_rgb
from mmseg.datasets.transforms import PackSegInputs
from mmseg.registry import HOOKS


def add_tensorboard_image(visualizer, name, image, step):
    """Write an image only to TensorBoard, bypassing LocalVisBackend."""
    tensorboard_backend = next(
        (backend for backend in visualizer._vis_backends.values()
         if isinstance(backend, TensorboardVisBackend)),
        None)
    if tensorboard_backend is None:
        raise RuntimeError('Visualization requires a TensorboardVisBackend')
    tensorboard_backend.add_image(name, image, step=step)


def render_prediction_overlay(image, prediction, alpha=0.5):
    """Draw only predicted foreground pixels in green over the RGB image."""
    height, width = image.shape[:2]
    if prediction.shape != (height, width):
        raise ValueError('Prediction mask and image must have matching dimensions')
    if not np.isin(prediction, [0, 1]).all():
        raise ValueError('Prediction mask must use binary classes 0/1')
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')

    overlay = image.copy()
    foreground = prediction == 1
    # Images in this project are RGB, so [0, 255, 0] is green.
    overlay[foreground] = (
        image[foreground] * (1 - alpha) +
        np.array([0, 255, 0], dtype=np.uint8) * alpha).astype(np.uint8)
    return overlay


def render_fixed_comparison(image, ground_truth, prediction, alpha=0.5):
    """Original | binary GT | binary prediction | foreground-only overlay."""
    height, width = image.shape[:2]
    if ground_truth.shape != (height, width) or prediction.shape != (height, width):
        raise ValueError('Fixed preview image and masks must have matching dimensions')
    if not np.isin(ground_truth, [0, 1]).all() or not np.isin(prediction, [0, 1]).all():
        raise ValueError('Fixed preview masks must use binary classes 0/1')
    gt_image = np.repeat((ground_truth.astype(np.uint8)*255)[..., None], 3, axis=2)
    pred_image = np.repeat((prediction.astype(np.uint8)*255)[..., None], 3, axis=2)
    overlay = render_prediction_overlay(image, prediction, alpha)
    panels = []
    for title, panel in zip(('Original', 'GT (white = PV)', 'Prediction (white = PV)',
                             'Overlay (prediction)'),
                            (image, gt_image, pred_image, overlay)):
        header = np.full((32, width, 3), 24, dtype=np.uint8)
        cv2.putText(header, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(np.concatenate((header, panel), axis=0))
    return np.concatenate(panels, axis=1)


@HOOKS.register_module()
class FixedSampleVisualizationHook(Hook):
    """Use native val_step and visualizer backends for four-panel comparisons.

    ``samples`` contains img_path / seg_map_path pairs relative to data_root.
    Runs only on rank zero, after training updates and checkpoint hooks.
    """

    priority = 'LOWEST'

    def __init__(self, data_root, samples, interval=1000, draw_last=True, alpha=0.5):
        if interval < 1:
            raise ValueError('Fixed-sample interval must be positive')
        if not samples:
            raise ValueError('At least one fixed image/label pair is required')
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be between 0 and 1')
        self.data_root = Path(data_root)
        self.samples = copy.deepcopy(samples)
        self.interval = interval
        self.draw_last = draw_last
        self.alpha = alpha
        self._resolved_samples = []
        self._pipeline = None
        self._last_step = None

    @master_only
    def before_train(self, runner):
        self._resolved_samples = []
        for sample in self.samples:
            image = (self.data_root / sample['img_path']).resolve()
            label = (self.data_root / sample['seg_map_path']).resolve()
            for path in (image, label):
                if not path.is_file():
                    raise FileNotFoundError(f'Fixed visualization file does not exist: {path}')
            if any(image == previous[0] for previous in self._resolved_samples):
                raise ValueError(f'Duplicate fixed image: {image}')
            self._resolved_samples.append((image, label))
            runner.logger.info(f'Fixed visualization sample: image={image}; label={label}')
        # No random transforms: every snapshot uses the original image geometry.
        self._pipeline = Compose([LoadSolarImage(), LoadSolarAnnotations(), PackSegInputs()])

    @master_only
    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        step = runner.iter + 1
        if step == self._last_step:
            return
        if step % self.interval != 0 and not (self.draw_last and step == runner.max_iters):
            return
        if self._pipeline is None:
            raise RuntimeError('Fixed visualization hook must run before_train first')

        # Avoid distributed-wrapper collectives when only rank zero predicts.
        model = runner.model
        while is_model_wrapper(model):
            model = model.module
        training_flags = [(module, module.training) for module in model.modules()]
        devices = sorted({parameter.device.index for parameter in model.parameters()
                          if parameter.is_cuda})
        numpy_state = np.random.get_state()
        python_state = random.getstate()
        visualizer = runner.visualizer
        try:
            model.eval()
            # Preserve CPU/CUDA RNG as well as model/BN/dropout training flags.
            with torch.random.fork_rng(devices=devices), torch.inference_mode():
                for index, (image_path, label_path) in enumerate(self._resolved_samples, 1):
                    packed = self._pipeline(dict(
                        img_path=str(image_path), seg_map_path=str(label_path),
                        label_map=None, reduce_zero_label=False, seg_fields=[]))
                    ground_truth = packed['data_samples'].gt_sem_seg.data[0].cpu().numpy().copy()
                    prediction = model.val_step(pseudo_collate([packed]))[0]
                    pred_mask = prediction.pred_sem_seg.data[0].detach().cpu().numpy()
                    comparison = render_fixed_comparison(
                        read_rgb(image_path), ground_truth, pred_mask, self.alpha)
                    add_tensorboard_image(
                        visualizer,
                        f'fixed_val_{index:02d}_{image_path.stem}',
                        comparison, step=step)
        finally:
            for module, training in training_flags:
                module.training = training
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        self._last_step = step
        runner.logger.info(
            f'Fixed validation previews saved at train iteration {step}: '
            f'{len(self._resolved_samples)} samples: Original | GT | Prediction | Overlay.')


@HOOKS.register_module()
class ValidationSampleVisualizationHook(Hook):
    """Show the first N validation samples at every validation round."""

    priority = 'LOWEST'

    def __init__(self, samples=4, alpha=0.5):
        if samples < 1:
            raise ValueError('samples must be positive')
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be between 0 and 1')
        self.samples = samples
        self.alpha = alpha
        self._saved = 0

    @master_only
    def before_val_epoch(self, runner):
        self._saved = 0

    @master_only
    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self._saved >= self.samples:
            return
        if outputs is None:
            raise RuntimeError('Validation visualization requires model outputs')

        batch_samples = []
        if isinstance(data_batch, dict):
            batch_samples = data_batch.get('data_samples', [])

        for index, prediction in enumerate(outputs):
            if self._saved >= self.samples:
                break
            image_path = prediction.metainfo.get('img_path')
            if not image_path and index < len(batch_samples):
                image_path = batch_samples[index].metainfo.get('img_path')
            if not image_path:
                raise RuntimeError('Validation sample does not contain img_path metadata')

            ground_truth = getattr(prediction, 'gt_sem_seg', None)
            if ground_truth is None and index < len(batch_samples):
                ground_truth = getattr(batch_samples[index], 'gt_sem_seg', None)
            if ground_truth is None:
                raise RuntimeError('Validation sample does not contain gt_sem_seg')

            pred_mask = prediction.pred_sem_seg.data
            ground_truth = ground_truth.data
            if isinstance(pred_mask, torch.Tensor):
                pred_mask = pred_mask.detach().cpu().numpy()
            if isinstance(ground_truth, torch.Tensor):
                ground_truth = ground_truth.detach().cpu().numpy()
            if pred_mask.ndim == 3:
                pred_mask = pred_mask[0]
            if ground_truth.ndim == 3:
                ground_truth = ground_truth[0]

            image_path = Path(image_path)
            comparison = render_fixed_comparison(
                read_rgb(image_path), ground_truth, pred_mask, self.alpha)
            self._saved += 1
            add_tensorboard_image(
                runner.visualizer,
                f'val_fixed_{self._saved:02d}_{image_path.stem}',
                comparison,
                step=runner.iter)


@HOOKS.register_module()
class TestPredictionVisualizationHook(Hook):
    """Save every 0/255 test prediction and show the first N in TensorBoard."""

    priority = 'LOWEST'

    def __init__(self, image_root, output_dir='vis', alpha=0.5,
                 tensorboard_images=20):
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be between 0 and 1')
        if tensorboard_images is not None and tensorboard_images < 0:
            raise ValueError('tensorboard_images must be non-negative or None')
        self.image_root = Path(image_root).resolve()
        self.output_dir = Path(output_dir)
        self.alpha = alpha
        self.tensorboard_images = tensorboard_images
        self._resolved_output_dir = None
        self._saved = 0

    @master_only
    def before_test(self, runner):
        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f'Test image directory does not exist: {self.image_root}')
        output_dir = self.output_dir
        if not output_dir.is_absolute():
            output_dir = Path(runner.work_dir) / runner.timestamp / output_dir
        self._resolved_output_dir = output_dir.resolve()
        self._resolved_output_dir.mkdir(parents=True, exist_ok=True)
        self._saved = 0

    @master_only
    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self._resolved_output_dir is None:
            raise RuntimeError('Test prediction hook must run before_test first')
        if outputs is None:
            raise RuntimeError('Test prediction hook requires model outputs')

        batch_samples = []
        if isinstance(data_batch, dict):
            batch_samples = data_batch.get('data_samples', [])

        for index, prediction in enumerate(outputs):
            image_path = prediction.metainfo.get('img_path')
            if not image_path and index < len(batch_samples):
                image_path = batch_samples[index].metainfo.get('img_path')
            if not image_path:
                raise RuntimeError('Test sample does not contain img_path metadata')

            image_path = Path(image_path).resolve()
            try:
                relative_path = image_path.relative_to(self.image_root)
            except ValueError as error:
                raise ValueError(
                    f'Test image is outside configured image_root: {image_path}') from error

            pred_mask = prediction.pred_sem_seg.data
            if isinstance(pred_mask, torch.Tensor):
                pred_mask = pred_mask.detach().cpu().numpy()
            if pred_mask.ndim == 3:
                pred_mask = pred_mask[0]

            image = read_rgb(image_path)
            ground_truth = getattr(prediction, 'gt_sem_seg', None)
            if ground_truth is None and index < len(batch_samples):
                ground_truth = getattr(batch_samples[index], 'gt_sem_seg', None)
            if ground_truth is None:
                raise RuntimeError('Test sample does not contain gt_sem_seg')
            ground_truth = ground_truth.data
            if isinstance(ground_truth, torch.Tensor):
                ground_truth = ground_truth.detach().cpu().numpy()
            if ground_truth.ndim == 3:
                ground_truth = ground_truth[0]

            output_path = self._resolved_output_dir / relative_path.with_suffix('.tif')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_mask = (pred_mask.astype(np.uint8) * 255)
            mask_image = Image.fromarray(output_mask, mode='L')
            try:
                mask_image.save(output_path)
            finally:
                mask_image.close()

            if (self.tensorboard_images is None or
                    self._saved < self.tensorboard_images):
                comparison = render_fixed_comparison(
                    image, ground_truth, pred_mask, self.alpha)
                add_tensorboard_image(
                    runner.visualizer,
                    f'test_fixed_{self._saved + 1:02d}_{image_path.stem}',
                    comparison,
                    step=batch_idx + 1)
            self._saved += 1

    @master_only
    def after_test(self, runner):
        if self._resolved_output_dir is not None:
            shown = self._saved if self.tensorboard_images is None else min(
                self._saved, self.tensorboard_images)
            runner.logger.info(
                f'Test 0/255 prediction masks saved: {self._saved} images -> '
                f'{self._resolved_output_dir}; TensorBoard four-panel comparisons: {shown}')
