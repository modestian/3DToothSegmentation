import sys
import os
import glob
import numpy as np
import warnings
import subprocess
import shutil

# 抑制sklearn KMeans的n_init FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.cluster._kmeans")

# ==========================================
# 日志美化工具类
# ==========================================
class Log:
    # 定义颜色代码
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    
    @staticmethod
    def header(title):
        print(f"\n{Log.HEADER}{'='*60}")
        print(f" {title.center(58)}")
        print(f"{'='*60}{Log.ENDC}")

    @staticmethod
    def section(title):
        print(f"\n{Log.BOLD}>> {title}{Log.ENDC}")

    @staticmethod
    def info(msg):
        print(f"  ℹ {msg}")

    @staticmethod
    def sub(msg):
        print(f"    - {msg}")
    
    @staticmethod
    def success(msg):
        print(f"  {Log.OKGREEN}✓ {msg}{Log.ENDC}")

    @staticmethod
    def warning(msg):
        print(f"  {Log.WARNING}⚠ {msg}{Log.ENDC}")

    @staticmethod
    def error(msg):
        print(f"  {Log.FAIL}✗ {msg}{Log.ENDC}")

    @staticmethod
    def pair(key, value):
        print(f"    {key:<15}: {Log.OKCYAN}{value}{Log.ENDC}")

# ==========================================
# 核心功能函数
# ==========================================

def setup_paths():
    Log.section("环境路径配置")
    
    possible_roots = [
        '/root/autodl-tmp/zac/ToothSeg',
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    ]
    
    found_root = None
    tooth_group_network_path = None
    
    for root in possible_roots:
        tgn_path = os.path.join(root, 'ToothGroupNetwork-main')
        if os.path.exists(tgn_path):
            found_root = root
            tooth_group_network_path = tgn_path
            Log.success(f"定位到项目根目录: {tgn_path}")
            break
    
    if not found_root:
        Log.error("未找到 ToothGroupNetwork-main 目录")
        Log.info("当前环境诊断信息:")
        Log.sub(f"工作目录: {os.getcwd()}")
        return None
    
    # 配置 sys.path
    if tooth_group_network_path not in sys.path:
        sys.path.insert(0, tooth_group_network_path)
        Log.sub("已添加项目主路径")
    
    external_libs_path = os.path.join(tooth_group_network_path, 'external_libs')
    if os.path.exists(external_libs_path) and external_libs_path not in sys.path:
        sys.path.insert(1, external_libs_path)
        Log.sub("已添加外部库路径")
    
    # 检查 pointops
    pointops_path = os.path.join(external_libs_path, 'pointops')
    if os.path.exists(pointops_path):
        Log.success("检测到 Pointops 库")
    else:
        Log.warning(f"未检测到 Pointops 库: {pointops_path}")
    
    return found_root

def check_dependencies():
    Log.section("依赖库检查")
    missing_deps = []
    pointops_warning = False
    
    deps_to_check = [
        ('torch', 'PyTorch'),
        ('sklearn', 'scikit-learn'),
        ('numpy', 'NumPy'),
        ('open3d', 'Open3D'),
        ('trimesh', 'trimesh')
    ]
    
    for imp_name, display_name in deps_to_check:
        try:
            __import__(imp_name)
            Log.sub(f"{display_name:<15} [已安装]")
        except ImportError:
            missing_deps.append((imp_name, display_name))
            Log.error(f"{display_name:<15} [未安装]")
    
    try:
        __import__('pointops_cuda')
        Log.sub(f"{'pointops_cuda':<15} [已安装]")
    except ImportError:
        pointops_warning = True
        Log.warning("pointops_cuda 未安装 (可能需要编译)")
    
    if missing_deps:
        Log.error("缺少必要依赖！")
        return False
    
    if pointops_warning:
        Log.info("提示: 如果只进行推理，CPU模式下可能不需要pointops_cuda")
    
    return True

def preprocess_model_file(input_file, output_dir):
    """
    处理模型文件：格式转换、信息提取、颜色添加
    """
    # 修复：在这里导入 trimesh 和 shutil，确保库已加载
    import trimesh
    import shutil

    file_name = os.path.basename(input_file)
    base_name = os.path.splitext(file_name)[0]
    file_ext = os.path.splitext(input_file)[1].lower()
    output_file_path = os.path.join(output_dir, f"{base_name}.obj")
    
    # 提取 Jaw 信息
    jaw_info = None
    if 'upper' in base_name.lower(): jaw_info = 'upper'
    elif 'lower' in base_name.lower(): jaw_info = 'lower'
    
    # 情况 A: 已经是 OBJ 文件
    if file_ext == '.obj':
        has_jaw_comment = False
        try:
            with open(input_file, 'r') as f:
                first_line = f.readline().strip()
                if first_line.startswith('#') and ('upper' in first_line.lower() or 'lower' in first_line.lower()):
                    has_jaw_comment = True
                    if not jaw_info: 
                        jaw_info = 'upper' if 'upper' in first_line.lower() else 'lower'
        except Exception:
            pass
        
        # 需要注入元数据
        if not has_jaw_comment and jaw_info:
            try:
                with open(input_file, 'r') as f: lines = f.readlines()
                insert_pos = 1 if (lines and lines[0].strip().startswith('#')) else 0
                lines.insert(insert_pos, f"# {jaw_info}\n")
                
                with open(output_file_path, 'w') as f: f.writelines(lines)
                return output_file_path, True
            except Exception:
                pass
        
        # 直接复制
        try:
            shutil.copy2(input_file, output_file_path)
            return output_file_path, True
        except Exception:
            return input_file, False
    
    # 情况 B: 非 OBJ 文件 (STL, PLY 等)
    try:
        mesh = trimesh.load(input_file)
        
        # 添加默认颜色
        if hasattr(mesh, 'vertices'):
            colors = np.ones((len(mesh.vertices), 3)) * 0.50196078
            mesh.visual.vertex_colors = colors
        
        mesh.export(output_file_path)
        
        # 注入 Jaw 信息
        if jaw_info:
            with open(output_file_path, 'r') as f: lines = f.readlines()
            insert_pos = 1 if (lines and lines[0].strip().startswith('#')) else 0
            lines.insert(insert_pos, f"# {jaw_info}\n")
            with open(output_file_path, 'w') as f: f.writelines(lines)
            
        return output_file_path, True
        
    except Exception as e:
        Log.error(f"转换失败 {file_name}: {e}")
        return input_file, False

def generate_visualization_command(original_file, project_root):
    """
    生成可视化命令
    
    Args:
        original_file: 原始输入文件路径
        project_root: 项目根目录路径
        
    Returns:
        可视化命令字符串
    """
    # 获取基础文件名（去掉扩展名）
    base_name = os.path.basename(original_file).split('.')[0]
    
    # 构建结果JSON路径
    pred_json_path = os.path.join(project_root, 'ResultJson', f"{base_name}_results.json")
    
    # 构建可能的网格文件路径
    aligned_meshes_dir = os.path.join(project_root, 'AlignedMeshes')
    
    # 检查去噪后的对齐文件
    denoised_aligned_path = os.path.join(aligned_meshes_dir, f"{base_name}_denoised_aligned.obj")
    # 检查普通对齐文件
    original_aligned_path = os.path.join(aligned_meshes_dir, f"{base_name}_aligned.obj")
    
    # 确定使用哪个网格文件，优先从AlignedMeshes目录读取
    if os.path.exists(denoised_aligned_path):
        mesh_path = denoised_aligned_path
    elif os.path.exists(original_aligned_path):
        mesh_path = original_aligned_path
    else:
        # 如果都没有，使用转换后的文件作为备选
        converted_obj_dir = os.path.join(project_root, 'ConvertedOBJ')
        mesh_path = os.path.join(converted_obj_dir, f"{base_name}.obj")
    
    # 构建输出文件路径
    output_path = os.path.join(project_root, f"{base_name}_visualized.ply")
    
    # 构建可视化命令
    visualize_script = os.path.join(project_root, 'ToothGroupNetwork-main', 'simple_tooth_visualize.py')
    # 为路径参数添加引号，避免空格问题
    command = f"python \"{visualize_script}\" --mesh_path \"{mesh_path}\" --pred_json_path \"{pred_json_path}\" --output_file \"{output_path}\""
    
    return command

def main():
    Log.header("ToothSeg 3D 牙齿分割流水线")
    
    # 1. 环境检查
    if not check_dependencies(): return
    project_root = setup_paths()
    if not project_root: return
    
    # 用于记录处理过的文件，后续生成可视化命令
    processed_files = []
    
    # 2. 导入核心模块
    Log.section("加载核心模块")
    try:
        from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
        from predict_utils import ScanSegmentation
        import torch
        Log.success("核心分割模块导入成功")
    except ImportError as e:
        Log.error(f"模块导入失败: {e}")
        return

    # 3. 路径配置
    Log.section("路径配置确认")
    data_dir = os.path.join(project_root, 'Input')
    model_dir = os.path.join(project_root, '3dteethseg', 'ckpts(new)')
    save_dir = os.path.join(project_root, 'ResultJson')
    converted_obj_dir = os.path.join(project_root, 'ConvertedOBJ')
    denoised_obj_dir = os.path.join(project_root, 'DenoisedOBJ')
    aligned_meshes_dir = os.path.join(project_root, 'AlignedMeshes')
    align_script_path = os.path.join(project_root, 'Function', 'rotate_dir.py')
    denoise_script_path = os.path.join(project_root, 'Function', 'headless_denoise.py')

    os.makedirs(converted_obj_dir, exist_ok=True)
    os.makedirs(denoised_obj_dir, exist_ok=True)
    os.makedirs(aligned_meshes_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    Log.pair("输入目录", data_dir)
    Log.pair("模型目录", model_dir)
    Log.pair("结果目录", save_dir)
    Log.pair("转换缓存", converted_obj_dir)
    Log.pair("去噪缓存", denoised_obj_dir)
    Log.pair("对齐缓存", aligned_meshes_dir)

    # 4. 模型加载
    Log.section("初始化神经网络")
    tgnet_fps_path = os.path.join(model_dir, 'tgnet_fps.h5')
    tgnet_bdl_path = os.path.join(model_dir, 'tgnet_bdl.h5')

    if not (os.path.exists(tgnet_fps_path) and os.path.exists(tgnet_bdl_path)):
        Log.error("模型权重文件缺失")
        return

    if torch.cuda.is_available():
        Log.info(f"使用计算设备: GPU ({torch.cuda.get_device_name(0)})")
    else:
        Log.warning("使用计算设备: CPU")

    try:
        model = make_inference_pipeline('tgnet', [tgnet_fps_path, tgnet_bdl_path])
        pred_obj = ScanSegmentation(model)
        Log.success("TGNet 模型加载完毕")
    except Exception as e:
        Log.error(f"模型加载失败: {e}")
        return

    # 5. 扫描输入文件
    Log.section("扫描输入文件")
    supported_extensions = ['*.obj', '*.stl', '*.ply', '*.off']
    model_files = []
    for ext in supported_extensions:
        model_files.extend(glob.glob(os.path.join(data_dir, ext)))
    model_files = list(set(model_files))

    if not model_files:
        Log.warning("未找到可处理的3D文件")
        return
    Log.info(f"待处理文件数量: {len(model_files)}")

    # 6. 预处理 (转换格式)
    Log.section("预处理阶段 (Format Conversion)")
    converted_files = []
    for i, model_file in enumerate(model_files):
        # 实时覆盖打印进度
        print(f"  [{i+1}/{len(model_files)}] 处理: {os.path.basename(model_file)}", end="\r")
        obj_file, _ = preprocess_model_file(model_file, converted_obj_dir)
        converted_files.append((obj_file, model_file))
    print(f"  {Log.OKGREEN}✓ 所有文件预处理完成{Log.ENDC}                 ")

    # 7. 去噪处理
    Log.section("去噪处理阶段 (Denoising)")
    user_input = input(f"  {Log.BOLD}? 是否执行自动去噪? (y/n) [n]: {Log.ENDC}").strip().lower()
    
    denoised_files = []
    if user_input == 'y':
        Log.info("正在执行 headless_denoise.py ...")
        try:
            # 为每个转换后的文件单独调用去噪脚本
            for i, (converted_file, original_file) in enumerate(converted_files):
                base_name = os.path.basename(converted_file).split('.')[0]
                print(f"  [{i+1}/{len(converted_files)}] 去噪: {base_name}")
                
                # 构建去噪命令
                denoise_args = [
                    sys.executable, denoise_script_path,
                    '--file', os.path.basename(converted_file),
                    '--iterations', '3',
                    '--lamb', '0.5',
                    '--threshold', '0.01'
                ]
                
                result = subprocess.run(
                    denoise_args,
                    check=True, capture_output=True, text=True
                )
                
                    # 构造去噪后的文件路径，格式为 {源文件名}_denoised.obj
                base_name = os.path.splitext(os.path.basename(converted_file))[0]
                denoised_file = os.path.join(denoised_obj_dir, f"{base_name}_denoised.obj")
                
                # 验证文件是否实际生成
                if os.path.exists(denoised_file):
                    Log.sub(f"已生成去噪文件: {denoised_file}")
                else:
                    Log.warning(f"警告: 未找到去噪文件 {denoised_file}")
                    
                denoised_files.append((denoised_file, original_file))
            
            Log.success("去噪脚本执行完毕")
        except subprocess.CalledProcessError as e:
            Log.error(f"去噪脚本出错: {e.stderr}")
            # 如果去噪失败，使用原始转换文件
            denoised_files = converted_files
    else:
        Log.info("跳过去噪处理")
        denoised_files = converted_files
    
    # 8. 方向对齐 (用户交互)
    Log.section("方向对齐阶段 (Alignment)")
    user_input = input(f"  {Log.BOLD}? 是否执行自动方向对齐? (y/n) [n]: {Log.ENDC}").strip().lower()
    
    if user_input == 'y':
        Log.info("正在执行 rotate_dir.py ...")
        try:
            result = subprocess.run(
                [sys.executable, align_script_path, "--all"],
                check=True, capture_output=True, text=True
            )
            Log.success("方向对齐脚本执行完毕")
        except subprocess.CalledProcessError as e:
            Log.error(f"对齐脚本出错: {e.stderr}")
    else:
        Log.info("跳过方向对齐")

    # 9. 执行分割推理
    Log.section("推理阶段 (Inference)")
    
    for i, (denoised_file, original_file) in enumerate(denoised_files):
        base_name = os.path.basename(original_file).split('.')[0]
        
        # 确定使用哪个文件（对齐版 vs 去噪版 vs 转换版）
        aligned_file_name = os.path.basename(denoised_file)
        aligned_file = os.path.join(aligned_meshes_dir, aligned_file_name)
        
        if os.path.exists(aligned_file):
            target_file = aligned_file
            status_tag = "Aligned"
        elif denoised_file.startswith(denoised_obj_dir):
            target_file = denoised_file
            status_tag = "Denoised"
        else:
            target_file = denoised_file
            status_tag = "Raw"
            
        output_json = os.path.join(save_dir, f"{base_name}_results.json")
        
        Log.info(f"[{i+1}/{len(converted_files)}] 正在分割 ({status_tag}): {base_name}")
        
        try:
            pred_obj.process(target_file, output_json)
            processed_files.append(original_file)  # 记录处理过的文件
        except Exception as e:
            Log.error(f"分割失败 {base_name}: {e}")

    # 任务结束，不显示指令方框
    print() # 空一行
    Log.success("所有任务处理完成")
    
    # 生成并显示可视化命令
    if processed_files:
        Log.section("生成可视化命令")
        Log.info("执行以下命令进行可视化：")
        for i, file_path in enumerate(processed_files):
            try:
                command = generate_visualization_command(file_path, project_root)
                Log.sub(f"[{i+1}] {command}")
            except Exception as e:
                Log.warning(f"无法生成可视化命令 {os.path.basename(file_path)}: {e}")

if __name__ == "__main__":
    main()