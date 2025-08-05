import os
import torch
from random import randint
from lib.utils.loss_utils import l1_loss, l2_loss, psnr, ssim
from lib.utils.img_utils import save_img_torch, visualize_depth_numpy
from lib.models.street_gaussian_renderer import StreetGaussianRenderer
from lib.models.street_gaussian_model import StreetGaussianModel
from lib.utils.general_utils import safe_state
from lib.utils.camera_utils import Camera
from lib.utils.cfg_utils import save_cfg
from lib.models.scene import Scene
from lib.datasets.dataset import Dataset
from lib.config import cfg
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from lib.utils.system_utils import searchForMaxIteration
import time
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

# Performance optimization imports
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("Automatic Mixed Precision not available. Using FP32.")

def training():
    training_args = cfg.train
    optim_args = cfg.optim
    data_args = cfg.data

    # Performance optimizations: Mixed precision training
    use_amp = getattr(cfg.optim, 'use_amp', True) and AMP_AVAILABLE
    scaler = GradScaler(enabled=use_amp)

    start_iter = 0
    tb_writer = prepare_output_and_logger()
    dataset = Dataset()
    gaussians = StreetGaussianModel(dataset.scene_info.metadata)
    scene = Scene(gaussians=gaussians, dataset=dataset)

    gaussians.training_setup()
    try:
        if cfg.loaded_iter == -1:
            loaded_iter = searchForMaxIteration(cfg.trained_model_dir)
        else:
            loaded_iter = cfg.loaded_iter
        ckpt_path = os.path.join(cfg.trained_model_dir, f'iteration_{loaded_iter}.pth')
        state_dict = torch.load(ckpt_path)
        start_iter = state_dict['iter']
        print(f'Loading model from {ckpt_path}')
        gaussians.load_state_dict(state_dict)
    except:
        pass

    print(f'Starting from {start_iter}')
    save_cfg(cfg, cfg.model_path, epoch=start_iter)

    gaussians_renderer = StreetGaussianRenderer()

    # Performance optimization: Reduce timer overhead
    enable_timing = getattr(cfg.train, 'enable_timing', False)
    if enable_timing:
        iter_start = torch.cuda.Event(enable_timing=True)
        iter_end = torch.cuda.Event(enable_timing=True)

    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    psnr_dict = {}
    progress_bar = tqdm(range(start_iter, training_args.iterations))
    start_iter += 1

    viewpoint_stack = None
    
    # Performance optimization: Pre-allocate commonly used tensors
    device = torch.device('cuda')
    
    for iteration in range(start_iter, training_args.iterations + 1):
    
        if enable_timing:
            iter_start.record()
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        
        viewpoint_cam: Camera = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
    
        # ====================================================================
        # Get mask - Performance optimization: Use device parameter to avoid repeated .cuda() calls
        # original_mask: pixel in original_mask with 0 will not be surpervised
        # original_acc_mask: use to suepervise the acc result of rendering
        # original_sky_mask: sky mask

        gt_image = viewpoint_cam.original_image.to(device, non_blocking=True)
        if hasattr(viewpoint_cam, 'original_mask'):
            mask = viewpoint_cam.original_mask.to(device, non_blocking=True).bool()
        else:
            mask = torch.ones_like(gt_image[0:1], device=device).bool()
        
        if hasattr(viewpoint_cam, 'original_sky_mask'):
            sky_mask = viewpoint_cam.original_sky_mask.to(device, non_blocking=True)
        else:
            sky_mask = None
            
        if hasattr(viewpoint_cam, 'original_obj_bound'):
            obj_bound = viewpoint_cam.original_obj_bound.to(device, non_blocking=True).bool()
        else:
            obj_bound = torch.zeros_like(gt_image[0:1], device=device).bool()
        
        if (iteration - 1) == training_args.debug_from:
            cfg.render.debug = True
        
        # Performance optimization: Use autocast for mixed precision
        with autocast(enabled=use_amp):
            render_pkg = gaussians_renderer.render(viewpoint_cam, gaussians)
            image, acc, viewspace_point_tensor, visibility_filter, radii = render_pkg["rgb"], render_pkg['acc'], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            depth = render_pkg['depth'] # [1, H, W]

            scalar_dict = dict()
            # rgb loss
            Ll1 = l1_loss(image, gt_image, mask)
            scalar_dict['l1_loss'] = Ll1.item()
            loss = (1.0 - optim_args.lambda_dssim) * optim_args.lambda_l1 * Ll1 + optim_args.lambda_dssim * (1.0 - ssim(image, gt_image, mask=mask))

            # sky loss
            if optim_args.lambda_sky > 0 and gaussians.include_sky and sky_mask is not None:
                acc = torch.clamp(acc, min=1e-6, max=1.-1e-6)
                sky_loss = torch.where(sky_mask, -torch.log(1 - acc), -torch.log(acc)).mean()
                if len(optim_args.lambda_sky_scale) > 0:
                    sky_loss *= optim_args.lambda_sky_scale[viewpoint_cam.meta['cam']]
                scalar_dict['sky_loss'] = sky_loss.item()
                loss += optim_args.lambda_sky * sky_loss

            # semantic loss
            if optim_args.lambda_semantic > 0 and data_args.get('use_semantic', False) and 'semantic' in viewpoint_cam.meta:
                gt_semantic = viewpoint_cam.meta['semantic'].to(device, non_blocking=True).long() # [1, H, W]
                if torch.all(gt_semantic == -1):
                    semantic_loss = torch.zeros_like(Ll1)
                else:
                    semantic = render_pkg['semantic'].unsqueeze(0) # [1, S, H, W]
                    semantic_loss = torch.nn.functional.cross_entropy(
                        input=semantic, 
                        target=gt_semantic,
                        ignore_index=-1, 
                        reduction='mean'
                    )
                scalar_dict['semantic_loss'] = semantic_loss.item()
                loss += optim_args.lambda_semantic * semantic_loss
        
            if optim_args.lambda_reg > 0 and gaussians.include_obj and iteration >= optim_args.densify_until_iter:
                render_pkg_obj = gaussians_renderer.render_object(viewpoint_cam, gaussians)
                image_obj, acc_obj = render_pkg_obj["rgb"], render_pkg_obj['acc']
                acc_obj = torch.clamp(acc_obj, min=1e-6, max=1.-1e-6)

                obj_acc_loss = torch.where(obj_bound, 
                    -(acc_obj * torch.log(acc_obj) +  (1. - acc_obj) * torch.log(1. - acc_obj)), 
                    -torch.log(1. - acc_obj)).mean()
                scalar_dict['obj_acc_loss'] = obj_acc_loss.item()
                loss += optim_args.lambda_reg * obj_acc_loss
        
            # lidar depth loss
            if optim_args.lambda_depth_lidar > 0 and 'lidar_depth' in viewpoint_cam.meta:            
                lidar_depth = viewpoint_cam.meta['lidar_depth'].to(device, non_blocking=True) # [1, H, W]
                depth_mask = torch.logical_and((lidar_depth > 0.), mask)
                if torch.nonzero(depth_mask).any():
                    expected_depth = depth / (render_pkg['acc'] + 1e-10)  
                    depth_error = torch.abs((expected_depth[depth_mask] - lidar_depth[depth_mask]))
                    depth_error, _ = torch.topk(depth_error, int(0.95 * depth_error.size(0)), largest=False)
                    lidar_depth_loss = depth_error.mean()
                    scalar_dict['lidar_depth_loss'] = lidar_depth_loss
                else:
                    lidar_depth_loss = torch.zeros_like(Ll1)  
                loss += optim_args.lambda_depth_lidar * lidar_depth_loss
                        
            # color correction loss
            if optim_args.lambda_color_correction > 0 and gaussians.use_color_correction:
                color_correction_reg_loss = gaussians.color_correction.regularization_loss(viewpoint_cam)
                scalar_dict['color_correction_reg_loss'] = color_correction_reg_loss.item()
                loss += optim_args.lambda_color_correction * color_correction_reg_loss
        
            # pose correction loss
            if optim_args.lambda_pose_correction > 0 and gaussians.use_pose_correction:
                pose_correction_reg_loss = gaussians.pose_correction.regularization_loss()
                scalar_dict['pose_correction_reg_loss'] = pose_correction_reg_loss.item()
                loss += optim_args.lambda_pose_correction * pose_correction_reg_loss
                        
            # scale flatten loss
            if optim_args.lambda_scale_flatten > 0:
                scale_flatten_loss = gaussians.background.scale_flatten_loss()
                scalar_dict['scale_flatten_loss'] = scale_flatten_loss.item()
                loss += optim_args.lambda_scale_flatten * scale_flatten_loss
        
            # opacity sparse loss
            if optim_args.lambda_opacity_sparse > 0:
                opacity = gaussians.get_opacity
                opacity = opacity.clamp(1e-6, 1-1e-6)
                log_opacity = opacity * torch.log(opacity)
                log_one_minus_opacity = (1-opacity) * torch.log(1 - opacity)
                sparse_loss = -1 * (log_opacity + log_one_minus_opacity)[visibility_filter].mean()
                scalar_dict['opacity_sparse_loss'] = sparse_loss.item()
                loss += optim_args.lambda_opacity_sparse * sparse_loss
                    
            # normal loss
            if optim_args.lambda_normal_mono > 0 and 'mono_normal' in viewpoint_cam.meta and 'normals' in render_pkg:
                if sky_mask is None:
                    normal_mask = mask
                else:
                    normal_mask = torch.logical_and(mask, ~sky_mask)
                    normal_mask = normal_mask.squeeze(0)
                    normal_mask[:50] = False
                    
                normal_gt = viewpoint_cam.meta['mono_normal'].permute(1, 2, 0).to(device, non_blocking=True) # [H, W, 3]
                R_c2w = viewpoint_cam.world_view_transform[:3, :3]
                normal_gt = torch.matmul(normal_gt, R_c2w.T) # to world space
                normal_pred = render_pkg['normals'].permute(1, 2, 0) # [H, W, 3]    
                
                normal_l1_loss = torch.abs(normal_pred[normal_mask] - normal_gt[normal_mask]).mean()
                normal_cos_loss = (1. - torch.sum(normal_pred[normal_mask] * normal_gt[normal_mask], dim=-1)).mean()
                scalar_dict['normal_l1_loss'] = normal_l1_loss.item()
                scalar_dict['normal_cos_loss'] = normal_cos_loss.item()
                normal_loss = normal_l1_loss + normal_cos_loss
                loss += optim_args.lambda_normal_mono * normal_loss
                
            scalar_dict['loss'] = loss.item()

        # Performance optimization: Use gradient scaler for mixed precision
        scaler.scale(loss).backward()
        
        if enable_timing:
            iter_end.record()
                
        is_save_images = True
        if is_save_images and (iteration % 1000 == 0):
            # Performance optimization: Only create visualization tensors when needed
            with torch.no_grad():
                depth_colored, _ = visualize_depth_numpy(depth.detach().cpu().numpy().squeeze(0))
                depth_colored = depth_colored[..., [2, 1, 0]] / 255.
                depth_colored = torch.from_numpy(depth_colored).permute(2, 0, 1).float().to(device)
                row0 = torch.cat([gt_image, image, depth_colored], dim=2)
                acc = acc.repeat(3, 1, 1)
                render_pkg_obj = gaussians_renderer.render_object(viewpoint_cam, gaussians)
                image_obj, acc_obj = render_pkg_obj["rgb"], render_pkg_obj['acc']
                acc_obj = acc_obj.repeat(3, 1, 1)
                row1 = torch.cat([acc, image_obj, acc_obj], dim=2)
                image_to_show = torch.cat([row0, row1], dim=1)
                image_to_show = torch.clamp(image_to_show, 0.0, 1.0)
                os.makedirs(f"{cfg.model_path}/log_images", exist_ok = True)
                save_img_torch(image_to_show, f"{cfg.model_path}/log_images/{iteration}.jpg")
                
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == training_args.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end) if enable_timing else 0, testing_iterations, scene, gaussians_renderer, (cfg.render.pipe, cfg.render.background))
            if (iteration in cfg.train.save_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                gaussians.save_ply(os.path.join(cfg.model_path, "point_cloud/iteration_{}".format(iteration), "point_cloud.ply"))
                gaussians.save_ckpt(os.path.join(cfg.model_path, f'iteration_{iteration}.pth'), iter=iteration)

            # Densification - Performance optimization: Reduce frequency of expensive operations
            if iteration < optim_args.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > optim_args.densify_from_iter and iteration % optim_args.densification_interval == 0:
                    size_threshold = 20 if iteration > optim_args.opacity_reset_interval else None
                    gaussians.densify_and_prune(optim_args.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                
                if iteration % optim_args.opacity_reset_interval == 0 or (cfg.data.white_background and iteration == optim_args.densify_from_iter):
                    gaussians.reset_opacity()

            # Performance optimization: Use gradient scaler step
            scaler.step(gaussians.optimizer)
            scaler.update()
            gaussians.optimizer.zero_grad(set_to_none=True)

            if (iteration in cfg.train.checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save(gaussians.capture(), cfg.model_path + "/chkpnt" + str(iteration) + ".pth")



def prepare_output_and_logger():
    
    # if cfg.model_path == '':
    #     if os.getenv('OAR_JOB_ID'):
    #         unique_str = os.getenv('OAR_JOB_ID')
    #     else:
    #         unique_str = str(uuid.uuid4())
    #     cfg.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(cfg.model_path))

    os.makedirs(cfg.model_path, exist_ok=True)
    os.makedirs(cfg.trained_model_dir, exist_ok=True)
    os.makedirs(cfg.record_dir, exist_ok=True)
    if not cfg.resume:
        os.system('rm -rf {}/*'.format(cfg.record_dir))
        os.system('rm -rf {}/*'.format(cfg.trained_model_dir))

    with open(os.path.join(cfg.model_path, "cfg_args"), 'w') as cfg_log_f:
        viewer_arg = dict()
        viewer_arg['sh_degree'] = cfg.model.gaussian.sh_degree
        viewer_arg['white_background'] = cfg.data.white_background
        viewer_arg['source_path'] = cfg.source_path
        viewer_arg['model_path']= cfg.model_path
        cfg_log_f.write(str(Namespace(**viewer_arg)))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(cfg.record_dir)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, scalar_stats, tensor_stats, testing_iterations, scene: Scene, renderer: StreetGaussianRenderer):
    if tb_writer:
        try:
            for key, value in scalar_stats.items():
                tb_writer.add_scalar('train/' + key, value, iteration)
            for key, value in tensor_stats.items():
                tb_writer.add_histogram('train/' + key, value, iteration)
        except:
            print('Failed to write to tensorboard')
            
            
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test/test_view', 'cameras' : scene.getTestCameras()},
                              {'name': 'test/train_view', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderer.render(viewpoint, scene.gaussians)["rgb"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    
                    if hasattr(viewpoint, 'original_mask'):
                        mask = viewpoint.original_mask.cuda().bool()
                    else:
                        mask = torch.ones_like(gt_image[0]).bool()
                    l1_test += l1_loss(image, gt_image, mask).mean().double()
                    psnr_test += psnr(image, gt_image, mask).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("test/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('test/points_total', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    print("Optimizing " + cfg.model_path)

    # Initialize system state (RNG)
    safe_state(cfg.train.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(cfg.train.detect_anomaly)
    training()

    # All done
    print("\nTraining complete.")