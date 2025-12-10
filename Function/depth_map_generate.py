import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.tri import Triangulation
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
tooth_labels = {
    'upper': {
        'central_incisor_left': 11,
        'central_incisor_right': 21,
        'first_molar_left': 16,
        'first_molar_right': 26
    },
    'lower': {
        'central_incisor_left': 31,
        'central_incisor_right': 41,
        'first_molar_left': 36,
        'first_molar_right': 46
    }
}

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    labels = np.array(data['labels']).reshape(-1)
    return labels

def determine_jaw_type_from_filename(filename):
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower:
        return 'lower'
    return 'upper'

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None:
        mesh.compute_vertex_normals()
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
    return mesh

def find_tooth_keypoints(mesh, labels, mesh_path):
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]
    
    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        # 如果找不到特定牙齿，尝试退化逻辑（这里简化处理，实际需更健壮）
        raise ValueError("无法找到中切牙顶点")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]
    
    # 简单的最高点逻辑
    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    mid_point = (l_top + r_top) / 2

    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    l_molar_point = vertices[l_molar_idx[np.argmax(vertices[l_molar_idx][:, 1])]]
    r_molar_point = vertices[r_molar_idx[np.argmax(vertices[r_molar_idx][:, 1])]]

    return mid_point, l_molar_point, r_molar_point

def calculate_plane_equation(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

def find_matching_json(base_name, json_folder):
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    return None

def project_mesh_with_camera(mesh, plane_params, keypoints, labels=None, project_only_teeth=False, 
                             focal_length=500, camera_distance=200):
    """
    [修改后] 模拟相机拍摄的透视投影算法
    
    :param focal_length: 焦距 (单位近似为像素或毫米比率，越大视野越窄)
    :param camera_distance: 相机距离平面的距离 (mm)
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    
    # 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: {len(mesh.faces)} -> {len(faces)} 面")
    
    # --- 1. 定义相机坐标系 (View Matrix) ---
    # 相机位置：放置在平面中心沿法线方向向外 camera_distance 的位置
    # "另一侧"：通常法线指向牙齿上方（咬合面方向）。我们将相机放在上方往下看。
    # 为了稳健，我们确保相机在牙齿"上方" (Z值更大的一侧)
    
    # 构建解剖坐标系基向量
    origin = incisor # 以切牙点为中心
    z_axis_world = normal # 𬌗平面法线
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)

    # 相机参数
    camera_pos = origin + z_axis_world * camera_distance
    
    # --- 2. 世界坐标 -> 相机坐标变换 ---
    # 我们需要将所有点转换到以相机为原点，相机朝向为-Z轴的坐标系中
    # 向量：从相机指向顶点
    vec_cam_to_vertex = vertices - camera_pos
    
    # 投影到相机的基向量上
    # 相机看向 -z_axis_world 方向 (即向下看)
    # 相机右方向为 x_axis_world
    # 相机上方向为 y_axis_world
    
    # x_cam: 右侧距离
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    # y_cam: 上方距离
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    # z_cam: 深度 (距离相机的距离)。
    # 注意：我们看向 -Z_world，所以深度 = dot(vec, -Z_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world)
    
    # --- 3. 透视投影 (Perspective Projection) ---
    # 简单的针孔相机模型: u = f * x / z, v = f * y / z
    # 避免除以零或负深度 (在相机背后的点)
    valid_depth_mask = z_cam > 1.0 
    
    # 初始化投影坐标
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    projected_points_2d = np.column_stack((u_coords, v_coords))
    
    # --- 4. 背面剔除 (Back-face Culling) ---
    # 计算视线向量 (相机位置 - 面中心) 与 面法线的点积
    # 简化版：由于相机在正上方，近似等同于 face_normal dot camera_view_dir < 0
    # camera_view_dir 是 -z_axis_world
    # 所以 dot(face_normal, -z_axis_world) < 0  =>  dot(face_normal, z_axis_world) > 0
    face_dots = np.dot(face_normals, z_axis_world)
    
    # 保留面向相机的面 (法线向上)
    visible_mask = face_dots > -0.2 
    visible_faces = faces[visible_mask]
    
    # --- 5. 深度排序 (Painter's Algorithm) ---
    # 计算每个面的平均深度 (距离相机的距离)
    d0 = z_cam[visible_faces[:, 0]]
    d1 = z_cam[visible_faces[:, 1]]
    d2 = z_cam[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    # 排序：从远到近画 (深度大的先画) -> argsort 默认从小到大，所以我们要逆序
    sort_indices = np.argsort(face_depths)[::-1]
    
    sorted_faces = visible_faces[sort_indices]
    sorted_depths = face_depths[sort_indices]
    
    # 保存 Z坐标 用于生成深度图 (这里 Z 即为距离相机的距离)
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'depths': sorted_depths,
        'vertex_depths': z_cam # 所有顶点的深度值
    }

def generate_perspective_depth_map(projection_result, output_path, dpi=600):
    """
    生成基于相机距离的深度图
    """
    points_2d = projection_result['points_2d']
    vertex_depths = projection_result['vertex_depths']
    faces = projection_result['faces']

    x = points_2d[:, 0]
    y = points_2d[:, 1]
    z = vertex_depths # 距离相机的距离

    # 1. 计算深度范围
    # 只要当前可见面的顶点深度
    active_indices = np.unique(faces)
    active_z = z[active_indices]
    
    # 自动计算范围
    # 近处 (牙尖): 深度值小 -> 颜色应该亮 (或暗，取决于习惯，通常深度图 近=黑/暗 远=白/亮，或者反过来)
    # 这里我们设定：近 (High features) = 白/亮，远 (Low/Gums) = 黑/暗
    # 但原始数据是距离：近=小值，远=大值。
    # 所以我们需要反转颜色映射，或者反转数值。
    
    z_min = np.percentile(active_z, 1) # 最近点 (牙尖)
    z_max = np.percentile(active_z, 99) # 最远点 (牙龈)
    
    print(f"相机深度范围: {z_min:.2f}mm (近) - {z_max:.2f}mm (远)")

    # 2. 绘图
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    ax.set_facecolor('black')

    triang = Triangulation(x, y, triangles=faces)

    # Gouraud Shading
    # cmap='gray_r' (Reverse Gray): 小值(近)变白，大值(远)变黑。
    # 这样牙尖(离相机近)是白的，牙龈深处是黑的，符合高度图的直觉。
    collection = ax.tripcolor(triang, z, shading='gouraud', cmap='gray_r', 
                             vmin=z_min, vmax=z_max, rasterized=True)

    # 3. 设置视野
    # 自动裁剪到内容区域
    active_x = x[active_indices]
    active_y = y[active_indices]
    
    # 增加边距确保不贴边
    x_range = active_x.max() - active_x.min()
    y_range = active_y.max() - active_y.min()
    margin = max(x_range, y_range) * 0.05
    
    ax.set_xlim(active_x.min() - margin, active_x.max() + margin)
    ax.set_ylim(active_y.min() - margin, active_y.max() + margin)

    ax.set_aspect('equal')
    plt.axis('off')

    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"透视深度图已保存: {output_path}")

def main():
    print("===== OBJ模型透视深度图生成工具 (相机模式) =====")
    
    try:
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"目录不存在: {ALIGNED_MESHES_DIR}")

        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到OBJ文件")

        # 简单的文件选择逻辑
        selected_obj = obj_files[0] # 默认选第一个，为了演示
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")
            
        while True:
            try:
                txt = input("请输入编号 (默认1): ")
                if txt.strip() == "":
                    choice = 0
                else:
                    choice = int(txt) - 1
                
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
            except: pass

        base_name = os.path.splitext(selected_obj)[0]
        json_path = find_matching_json(base_name, RESULT_DIR)
        
        # 如果找不到JSON，手动选择
        if not json_path:
            jsons = [f for f in os.listdir(RESULT_DIR) if f.endswith('.json')]
            if jsons:
                print("未自动匹配到JSON，请选择:")
                for i, f in enumerate(jsons, 1): print(f"{i}. {f}")
                json_path = os.path.join(RESULT_DIR, jsons[int(input("编号: "))-1])

        print(f"处理: {selected_obj}")
        
        mesh = load_mesh(os.path.join(ALIGNED_MESHES_DIR, selected_obj))
        labels = load_segmentation_result(json_path)

        if len(labels) != len(mesh.vertices):
            labels = labels[:len(mesh.vertices)]

        # 计算平面
        keypoints = find_tooth_keypoints(mesh, labels, os.path.join(ALIGNED_MESHES_DIR, selected_obj))
        p1, p2, p3 = keypoints
        plane_params = calculate_plane_equation(p1, p2, p3)
        
        # 范围选择
        # project_only_teeth = True (默认)
        
        # --- 设置相机参数 ---
        # camera_distance: 相机距离平面的高度 (mm)。200mm 是一个合理的微距拍摄距离。
        # focal_length: 焦距因子。值越大，透视畸变越小（越接近正交）；值越小，广角效果越强。
        # 500-1000 左右通常能产生比较自然的牙齿透视。
        cam_dist = 200 
        focal = 800
        
        print(f"\n配置相机: 距离={cam_dist}mm, 焦距因子={focal}")
        
        # 计算投影
        proj_result = project_mesh_with_camera(
            mesh, plane_params, keypoints, labels, 
            project_only_teeth=True, 
            focal_length=focal, 
            camera_distance=cam_dist
        )

        # 生成图片
        output_file = os.path.join(JAWPLANE_DIR, f"{base_name}_camera_depth.png")
        generate_perspective_depth_map(proj_result, output_file, dpi=600)

        print("\n===== 完成 =====")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()