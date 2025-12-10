import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection, PolyCollection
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
    print(f"成功加载分割结果: {json_path}")
    return labels

def determine_jaw_type_from_filename(filename):
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower or 'top' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower or 'bottom' in filename_lower:
        return 'lower'
    else:
        return 'upper'

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 加载OBJ模型，保留所有拓扑信息
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {file_path}")
    
    # 确保模型有顶点法线
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    # 确保模型有面法线
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
        
    return mesh

def find_tooth_keypoints(mesh, labels, mesh_path):
    """
    寻找构建坐标系的关键点
    """
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    # 找到左右中切牙
    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]

    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        raise ValueError("无法找到中切牙顶点，请检查分割结果")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]

    # 中切牙最高点
    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    mid_point = (l_top + r_top) / 2

    # 找到左右第一磨牙
    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    # 磨牙最高点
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
    # 尝试直接匹配
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            if base_name.lower() in file.lower():
                return os.path.join(json_folder, file)
    # 尝试模糊匹配
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    return None

def project_mesh_perspective_texture(mesh, plane_params, keypoints, labels=None, project_only_teeth=False, 
                                     focal_length=800, camera_distance=200):
    """
    [修改后] 基于透视投影的纹理投影算法
    相机参数：距离 200mm, 焦距 800
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    
    # 根据选择过滤只包含牙列的面
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: 原始面数 {len(mesh.faces)} -> 牙列面数 {len(faces)}")
    
    # --- 1. 构建解剖学局部坐标系 ---
    origin = incisor # 原点
    z_axis_world = normal # 𬌗平面法线 (也是相机观察方向的反方向)
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)
    
    # --- 2. 设置相机 ---
    # 相机放置在平面上方 200mm 处
    camera_pos = origin + z_axis_world * camera_distance
    
    # --- 3. 坐标变换 (World -> Camera View Space) ---
    vec_cam_to_vertex = vertices - camera_pos
    
    # 投影到相机坐标轴
    # Cam Right = X world
    # Cam Up    = Y world
    # Cam Fwd   = -Z world (看向下方)
    
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world) # 深度(距离相机的距离)
    
    # --- 4. 透视投影 (Perspective Divide) ---
    # 避免除以零或相机背后的点
    valid_depth_mask = z_cam > 1.0
    
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    # 透视公式: u = f * x / z
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    projected_points_2d = np.column_stack((u_coords, v_coords))
    
    # --- 5. 光照与剔除计算 ---
    # 计算面法线与相机方向(-Z_world)的点积
    # dot(face_normal, -z_axis_world)
    # 这等同于 -dot(face_normal, z_axis_world)
    # 在原代码中 face_dots = dot(face_normal, normal) 即 dot(face_normal, z_axis_world)
    # 所以面向相机的面，其 normal 与 z_axis_world 的夹角应小于 90度 (dot > 0)
    # 原逻辑是 face_dots > -0.1
    
    # 我们需要变换面法线到相机视角吗？不需要，点积在世界坐标系算是一样的。
    face_dots = np.dot(face_normals, z_axis_world)
    
    # 背面剔除
    visible_mask = face_dots > -0.2
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask]
    
    # --- 6. 深度排序 (Painter's Algorithm) ---
    # 使用 z_cam (距离相机的距离) 进行排序
    d0 = z_cam[visible_faces[:, 0]]
    d1 = z_cam[visible_faces[:, 1]]
    d2 = z_cam[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    # 从远到近绘制 (大深度 -> 小深度)
    sort_indices = np.argsort(face_depths)[::-1]
    
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'face_dots': sorted_dots  # 保持原有的光照计算方式
    }

def generate_texture_projection_perspective(projection_result, output_path, dpi=600):
    """
    绘制排序后的面片 (透视版)
    """
    points_2d = projection_result['points_2d']
    faces = projection_result['faces']
    face_dots = projection_result['face_dots']
    
    figsize = (10, 10)
    plt.figure(figsize=figsize, dpi=dpi, facecolor='white')
    
    # 颜色映射
    colors = face_dots
    colors = np.clip(colors, 0, 1)
    
    # 准备顶点数据用于 PolyCollection
    polys_verts = points_2d[faces]
    
    ax = plt.gca()
    
    # 使用 PolyCollection (比 PatchCollection + Polygon 循环快得多)
    # 设置 linewidths=0.5 和 edgecolors 与面颜色一致，可以消除透视下的微小缝隙
    collection = PolyCollection(
        polys_verts, 
        cmap='gray', 
        array=colors,
        edgecolors='face', # 边缘颜色同面颜色
        linewidths=0.2,    # 稍微填充缝隙
        antialiaseds=True,
        rasterized=True
    )
    
    collection.set_clim(0.2, 1.0) # 设置颜色范围
    ax.add_collection(collection)
    
    # 自动缩放坐标轴
    all_x = polys_verts[:, :, 0].flatten()
    all_y = polys_verts[:, :, 1].flatten()
    
    x_range = all_x.max() - all_x.min()
    y_range = all_y.max() - all_y.min()
    margin = max(x_range, y_range) * 0.05
    
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    
    plt.gca().set_aspect('equal')
    plt.axis('off')
    
    # 保存
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"透视纹理投影图像已保存至: {output_path}")

def main():
    print("===== OBJ模型透视纹理投影工具 (Dist=200, Focal=800) =====")
    
    try:
        # 1. 资源检查
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"目录不存在: {ALIGNED_MESHES_DIR}")

        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到OBJ文件")

        # 2. 文件选择
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")

        while True:
            try:
                choice = int(input("请输入要处理的模型文件编号: ")) - 1
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
                else:
                    print("无效选择")
            except ValueError:
                print("请输入数字")

        # 3. JSON匹配
        base_name = os.path.splitext(selected_obj)[0]
        json_path = find_matching_json(base_name, RESULT_DIR)
        
        if not json_path:
            json_files = [f for f in os.listdir(RESULT_DIR) if f.lower().endswith('.json')]
            if not json_files:
                raise FileNotFoundError("ResultJson为空")

            print("\n未找到自动匹配的JSON，请手动选择:")
            for i, f in enumerate(json_files, 1):
                print(f"{i}. {f}")

            while True:
                try:
                    c = int(input("请输入JSON编号: ")) - 1
                    if 0 <= c < len(json_files):
                        json_path = os.path.join(RESULT_DIR, json_files[c])
                        break
                    else:
                        print("无效选择")
                except ValueError:
                    print("输入数字")

        print(f"\n正在处理: {selected_obj}")
        print(f"对应标签: {os.path.basename(json_path)}")

        # 4. 数据加载
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, selected_obj)
        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        if len(labels) != len(mesh.vertices):
            print(f"警告: 顶点数({len(mesh.vertices)}) != 标签数({len(labels)})")
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        # 5. 计算关键点
        keypoints = find_tooth_keypoints(mesh, labels, mesh_path)
        p1, p2, p3 = keypoints

        # 6. 计算平面
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        plane_params = (a, b, c, d, normal)
        print(f"𬌗平面法线: {normal}")

        # 7. 用户选择投影范围
        print("\n投影范围选择:")
        print("1. 只投影牙列")
        print("2. 投影所有内容")
        while True:
            try:
                projection_choice = int(input("请输入选择: "))
                if projection_choice in [1, 2]:
                    project_only_teeth = (projection_choice == 1)
                    break
                else:
                    print("无效选择，请输入1或2")
            except ValueError:
                print("请输入数字")
        
        # 8. 执行透视投影计算
        print("\n执行透视投影计算 (Dist=200, Focal=800)...")
        # 这里替换了原有的 project_mesh_anatomical
        projection_result = project_mesh_perspective_texture(
            mesh, plane_params, keypoints, labels, project_only_teeth,
            focal_length=800, camera_distance=200
        )

        # 9. 生成图像
        texture_output = os.path.join(JAWPLANE_DIR, f"{base_name}_texture_projection_perspective.png")
        generate_texture_projection_perspective(projection_result, texture_output, dpi=600)

        print("\n===== 完成透视纹理投影 =====")

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()