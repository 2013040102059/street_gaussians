import numpy as np
import torch
import copy
import torch.nn as nn
import cv2
import math
from PIL import Image
from tqdm import tqdm
from lib.utils.general_utils import PILtoTorch, NumpytoTorch, matrix_to_quaternion
from lib.utils.graphics_utils import fov2focal, getProjectionMatrix, getWorld2View2, getProjectionMatrixK
from lib.datasets.base_readers import CameraInfo
from lib.config import cfg
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

# if training, put everything to cuda
# image_to_cuda = (cfg.mode == 'train') 

class Camera(nn.Module):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, K=None, gt_alpha_mask=None,
                 image_name="", uid=0, meta=dict(), trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda"):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.meta = meta
        self.trans = trans
        self.scale = scale
        
        # Performance optimization: Use data_device parameter consistently
        self.data_device = data_device

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        # Performance optimization: Use non_blocking=True for faster transfers
        if image is not None:
            self.original_image = image.clamp(0.0, 1.0).to(self.data_device, non_blocking=True)
            self.image_width = self.original_image.shape[2]
            self.image_height = self.original_image.shape[1]
        else:
            self.original_image = None
            self.image_width = None
            self.image_height = None

        if gt_alpha_mask is not None:
            self.original_image = self.original_image * gt_alpha_mask.to(self.data_device, non_blocking=True)
        else:
            self.original_image = self.original_image

        # Performance optimization: Pre-compute and cache transformations
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale), dtype=torch.float32).transpose(0, 1).to(self.data_device, non_blocking=True)
        if K is None:
            self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).to(self.data_device, non_blocking=True)
        else:
            self.projection_matrix = getProjectionMatrixFromK(K, H=self.image_height, W=self.image_width).transpose(0,1).to(self.data_device, non_blocking=True)
            self.K = torch.from_numpy(self.K).float().to(self.data_device, non_blocking=True)
        
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        
        # Performance optimization: Pre-compute commonly used values
        if 'ego_pose' in self.meta:
            self.ego_pose = torch.from_numpy(self.meta['ego_pose']).float().to(self.data_device, non_blocking=True)

        if 'extrinsic' in self.meta:
            self.intrinsic = K
            self.extrinsic = torch.from_numpy(self.meta['extrinsic']).float().to(self.data_device, non_blocking=True)

    def set_calib(self, K):
        self.intrinsic = K
        # self.fovx = focal2fov(K[0, 0], self.image_width)
        # self.fovy = focal2fov(K[1, 1], self.image_height)

        # Store as an array
        self.K = K
        K = K.copy()
        K[0, 2] = self.image_width - K[0, 2]
        K[1, 2] = self.image_height - K[1, 2]
        
        # Performance optimization: Use consistent device placement
        self.world_view_transform = torch.tensor(getWorld2View2(self.R, self.T, self.trans, self.scale), dtype=torch.float32).transpose(0, 1).to(self.data_device, non_blocking=True)
        
        self.projection_matrix = getProjectionMatrixFromK(K, H=self.image_height, W=self.image_width).transpose(0,1).to(self.data_device, non_blocking=True)
        self.K = torch.from_numpy(K).float().to(self.data_device, non_blocking=True)
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    
    def set_extrinsic(self, c2w):
        w2c = np.linalg.inv(c2w)
        R = w2c[:3, :3].T
        T = w2c[:3, 3]
        
        # set R, T
        self.R = R
        self.T = T
        
        # change attributes associated with R, T
        self.world_view_transform = torch.tensor(getWorld2View2(R, T, self.trans, self.scale), dtype=torch.float32).transpose(0, 1).to(self.data_device, non_blocking=True)
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    
    def set_intrinsic(self, K):
        self.K = torch.from_numpy(K).float().cuda()
        self.projection_matrix = getProjectionMatrixK(znear=self.znear, zfar=self.zfar, K=self.K, H=self.image_height, W=self.image_width).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
    
    def get_extrinsic(self):
        w2c = np.eye(4)
        w2c[:3, :3] = self.R.T
        w2c[:3, 3] = self.T
        c2w = np.linalg.inv(w2c)
        return c2w
    
    def get_intrinsic(self):
        ixt = self.K.cpu().numpy()
        return ixt
    
        
class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]

def loadmask(cam_info: CameraInfo, resolution, resize_mode):
    masks = dict()
    if cfg.data.type == 'Blender':
        resized_image_rgb = PILtoTorch(cam_info.image, resolution, resize_mode=Image.BILINEAR)
        assert resized_image_rgb.shape[1] == 4
        masks['original_mask'] = None
        masks['original_acc_mask'] = resized_image_rgb[3:4, ...].clamp(0, 1).bool()
    else:
        if cam_info.mask is not None:
            masks['original_mask'] = PILtoTorch(cam_info.mask, resolution, resize_mode=resize_mode).clamp(0, 1).bool()
        # else:
        #     masks['original_mask'] = None
            
        if cam_info.acc_mask is not None:
            masks['original_acc_mask'] = PILtoTorch(cam_info.acc_mask, resolution, resize_mode=resize_mode).clamp(0, 1).bool()
        # else:
        #     masks['original_acc_mask'] = None
                        
        if 'sky_mask' in cam_info.metadata:
            masks['original_sky_mask'] = PILtoTorch(cam_info.metadata['sky_mask'], resolution, resize_mode=resize_mode).clamp(0, 1).bool()
            del cam_info.metadata['sky_mask']
        # else:
        #     masks['original_sky_mask'] = None    
        
        if 'obj_bound' in cam_info.metadata:
            masks['original_obj_bound'] = PILtoTorch(cam_info.metadata['obj_bound'], resolution, resize_mode=resize_mode).clamp(0, 1).bool()
            del cam_info.metadata['obj_bound']
        
    return masks

def loadmetadata(metadata, resolution):
    output = copy.deepcopy(metadata)

    

    # semantic
    if 'semantic' in metadata:
        output['semantic'] = NumpytoTorch(metadata['semantic'], resolution, resize_mode=Image.NEAREST)
    
    # lidar_depth
    if 'lidar_depth' in metadata:
        output['lidar_depth'] = NumpytoTorch(metadata['lidar_depth'], resolution, resize_mode=Image.NEAREST)
    
    # mono depth
    if 'mono_depth' in metadata:
        output['mono_depth'] = NumpytoTorch(metadata['mono_depth'], resolution, resize_mode=Image.NEAREST)
        
    # mono normal
    if 'mono_normal' in metadata:
        output['mono_normal'] = NumpytoTorch(metadata['mono_normal'], resolution, resize_mode=Image.NEAREST)
    
    return output
        
WARNED = False
def loadCam(cam_info: CameraInfo, resolution_scale):
    orig_w, orig_h = cam_info.image.size
    if cfg.resolution in [1, 2, 4, 8]:
        scale = resolution_scale * cfg.resolution
        resolution = round(orig_w / scale), round(orig_h / scale)
    else:  # should be a type that converts to float
        if cfg.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / cfg.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    K = copy.deepcopy(cam_info.K)
    K[:2] /= scale

    image = PILtoTorch(cam_info.image, resolution, resize_mode=Image.BILINEAR)[:3, ...]
    masks = loadmask(cam_info, resolution, resize_mode=Image.NEAREST)
    metadata = loadmetadata(cam_info.metadata, resolution)
    
    return Camera(
        id=cam_info.uid, 
        R=cam_info.R, 
        T=cam_info.T, 
        FoVx=cam_info.FovX, 
        FoVy=cam_info.FovY, 
        K=K,
        image=image, 
        masks=masks,
        image_name=cam_info.image_name, 
        metadata=metadata,
    )

def cameraList_from_camInfos(cam_infos, resolution_scale):
    camera_list = []

    for i, cam_info in tqdm(enumerate(cam_infos)):
        camera_list.append(loadCam(cam_info, resolution_scale))

    return camera_list

def camera_to_JSON(id, camera: CameraInfo):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry

def make_rasterizer(camera, max_sh_degree, bg_color, scaling_modifier=1.0):
    # Performance optimization: Import locally to avoid overhead
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    
    tanfovx = math.tan(camera.FoVx * 0.5)
    tanfovy = math.tan(camera.FoVy * 0.5)

    # Performance optimization: Use more efficient settings
    raster_settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height),
        image_width=int(camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=max_sh_degree,
        campos=camera.camera_center,
        prefiltered=False,
        debug=cfg.render.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    return rasterizer
