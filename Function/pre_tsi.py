#日志非常完整的版本！！ 2025.12.03
import sys
import os
import glob
import tempfile
import numpy as np

# 添加更详细的路径检查和设置
def setup_paths():
    # 尝试多个可能的项目根路径
    possible_roots = [
        '/root/autodl-tmp/zac/ToothSeg',  # 云服务器路径
        os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # 相对路径（适应任何环境）
    ]
    
    found_root = None
    tooth_group_network_path = None
    
    # 检查每个可能的根路径
    for root in possible_roots:
        tgn_path = os.path.join(root, 'ToothGroupNetwork-main')
        print(f"检查路径: {tgn_path}")
        if os.path.exists(tgn_path):
            found_root = root
            tooth_group_network_path = tgn_path
            print(f"找到有效的项目路径: {tgn_path}")
            break
    
    # 如果找不到有效的路径，尝试诊断
    if not found_root:
        print("错误: 找不到ToothGroupNetwork-main目录")
        # 尝试获取当前目录结构，帮助调试
        current_dir = os.getcwd()
        print(f"当前工作目录: {current_dir}")
        try:
            print("当前目录内容:")
            for item in os.listdir('.'):
                print(f"  - {item}")
            
            # 尝试列出父目录内容，进一步帮助调试
            print("父目录内容:")
            for item in os.listdir('..'):
                print(f"  - {item}")
                
            # 尝试列出祖父目录内容
            print("祖父目录内容:")
            for item in os.listdir('../..'):
                print(f"  - {item}")
                
        except Exception as e:
            print(f"无法列出目录内容: {e}")
        return None
    
    # 将ToothGroupNetwork-main添加到系统路径
    if tooth_group_network_path not in sys.path:
        sys.path.insert(0, tooth_group_network_path)
        print(f"已将路径添加到sys.path: {tooth_group_network_path}")
    
    # 将external_libs目录添加到系统路径（解决pointops等内部库依赖）
    external_libs_path = os.path.join(tooth_group_network_path, 'external_libs')
    if os.path.exists(external_libs_path) and external_libs_path not in sys.path:
        sys.path.insert(1, external_libs_path)
        print(f"已将外部库路径添加到sys.path: {external_libs_path}")
    
    # 检查pointops目录是否存在
    pointops_path = os.path.join(external_libs_path, 'pointops')
    if os.path.exists(pointops_path):
        print(f"找到pointops目录: {pointops_path}")
    else:
        print(f"警告: 找不到pointops目录: {pointops_path}")
    
    # 打印当前sys.path，帮助调试
    print("当前Python路径:")
    for path in sys.path[:6]:  # 增加显示更多路径
        print(f"  - {path}")
    if len(sys.path) > 6:
        print(f"  - ... 还有{len(sys.path) - 6}个路径")
    
    return found_root  # 返回找到的项目根路径

# 检查必要的依赖是否安装
def check_dependencies():
    missing_deps = []
    pointops_warning = False
    
    # 检查关键依赖
    deps_to_check = [
        ('torch', 'PyTorch'),
        ('sklearn', 'scikit-learn'),
        ('numpy', 'NumPy'),
        ('open3d', 'Open3D'),
        ('trimesh', 'trimesh')
    ]
    
    print("检查必要的Python依赖...")
    for imp_name, display_name in deps_to_check:
        try:
            __import__(imp_name)
            print(f"✓ {display_name} 已安装")
        except ImportError:
            missing_deps.append((imp_name, display_name))
            print(f"✗ {display_name} 未安装")
    
    # 检查pointops相关模块 - 这可能需要编译安装
    try:
        # 尝试导入pointops_cuda
        __import__('pointops_cuda')
        print("✓ pointops_cuda 已安装")
    except ImportError:
        pointops_warning = True
        print("✗ pointops_cuda 未安装 - 这可能需要编译")
    
    if missing_deps:
        print("\n检测到缺少依赖包！请运行以下命令安装所需依赖：")
        print("pip install scikit-learn numpy open3d trimesh")
        print("注意：对于PyTorch，请根据您的CUDA版本安装对应版本")
        print("例如：pip install torch==1.7.1")
        return False
    
    if pointops_warning:
        print("\n注意：pointops_cuda模块缺失")
        print("这是一个自定义CUDA扩展，可能需要编译安装：")
        print("1. 进入项目的external_libs/pointops目录")
        print("2. 运行: python setup.py install")
        print("注意：这需要CUDA环境和适当的编译工具")
        print("提示：如果只需要使用模型进行推理，可以尝试修改代码使用CPU模式")
    
    return True

# 添加使用trimesh预处理模型文件的函数
def preprocess_model_file(input_file, output_dir):
    """
    使用trimesh库处理模型文件，确保返回的是OBJ格式并保存到output_dir
    无论输入是否已经是OBJ文件，都会复制到output_dir目录
    返回保存的文件路径和是否为转换/复制文件的标志
    """
    import trimesh
    import shutil
    
    # 获取文件扩展名（小写）
    file_ext = os.path.splitext(input_file)[1].lower()
    file_name = os.path.basename(input_file)
    base_name = os.path.splitext(file_name)[0]
    
    # 创建保存文件的路径
    output_file_path = os.path.join(output_dir, f"{base_name}.obj")
    
    # 尝试从文件名中提取jaw信息（upper或lower）
    jaw_info = None
    file_lower = base_name.lower()
    if 'upper' in file_lower:
        jaw_info = 'upper'
    elif 'lower' in file_lower:
        jaw_info = 'lower'
    
    # 如果已经是.obj文件
    if file_ext == '.obj':
        print(f"文件 {file_name} 已是OBJ格式，检查是否包含jaw信息并复制到转换目录...")
        
        # 读取文件的第一行，检查是否有jaw注释
        has_jaw_comment = False
        try:
            with open(input_file, 'r') as f:
                first_line = f.readline().strip()
                if first_line.startswith('#') and ('upper' in first_line.lower() or 'lower' in first_line.lower()):
                    has_jaw_comment = True
                    # 从第一行中提取jaw信息
                    if 'upper' in first_line.lower():
                        jaw_info = 'upper'
                    elif 'lower' in first_line.lower():
                        jaw_info = 'lower'
                    print(f"  已在现有OBJ文件中找到jaw信息: {jaw_info}")
        except Exception as e:
            print(f"  读取文件时出错: {e}")
        
        # 检查是否需要修改文件（添加jaw信息）或直接复制
        if not has_jaw_comment and jaw_info:
            print(f"  需要添加jaw注释到OBJ文件中...")
            try:
                # 读取原始内容
                with open(input_file, 'r') as f:
                    lines = f.readlines()
                
                # 检查第一行是否已经是注释行
                if lines and lines[0].strip().startswith('#'):
                    # 保留trimesh注释，在第二行添加jaw注释
                    lines.insert(1, f"# {jaw_info}\n")
                else:
                    # 在开头添加jaw注释
                    lines.insert(0, f"# {jaw_info}\n")
                
                # 写入新文件
                with open(output_file_path, 'w') as f:
                    f.writelines(lines)
                
                print(f"  已将文件复制并添加jaw信息到: {output_file_path}")
                return output_file_path, True
            except Exception as e:
                print(f"  修改文件时出错: {e}")
                # 如果修改失败，尝试直接复制
                print("  尝试直接复制文件到转换目录...")
        
        # 如果不需要修改或修改失败，直接复制文件到输出目录
        try:
            shutil.copy2(input_file, output_file_path)
            print(f"  已将文件复制到转换目录: {output_file_path}")
            return output_file_path, True
        except Exception as e:
            print(f"  复制文件时出错: {e}")
            print("  继续使用原始文件")
        
        # 如果没有jaw信息且无法从文件名中提取，添加警告
        if not jaw_info:
            print(f"  警告: 无法从文件名或文件内容中确定jaw信息(upper/lower)")
            print(f"  这可能导致推理失败，请考虑重命名文件以包含'upper'或'lower'关键字")
        
        return input_file, False
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 对于非OBJ文件（如STL等），转换为OBJ
    print(f"预处理文件: {input_file}")
    print(f"检测到格式: {file_ext}，正在转换为OBJ并添加灰度颜色信息...")
    
    try:
        # 加载模型文件
        mesh = trimesh.load(input_file)
        
        # 为网格顶点添加颜色属性 - 添加默认灰度颜色值 (0.50196078, 0.50196078, 0.50196078)
        # 这样生成的OBJ文件会包含顶点颜色信息，与ORDHT9TX_lower.obj格式一致
        if hasattr(mesh, 'vertices'):
            # 创建与顶点数量相同的颜色数组，全部填充灰度值
            colors = np.ones((len(mesh.vertices), 3)) * 0.50196078
            mesh.visual.vertex_colors = colors
            print(f"  成功为模型添加灰度颜色信息")
        
        # 导出为OBJ格式
        mesh.export(output_file_path)
        
        # 如果从文件名中提取到了jaw信息，需要修改OBJ文件添加注释
        if jaw_info:
            print(f"  添加jaw信息到转换后的OBJ文件: {jaw_info}")
            try:
                # 读取导出的内容
                with open(output_file_path, 'r') as f:
                    lines = f.readlines()
                
                # 检查第一行是否已经是注释行
                if lines and lines[0].strip().startswith('#'):
                    # 保留trimesh注释，在第二行添加jaw注释
                    lines.insert(1, f"# {jaw_info}\n")
                else:
                    # 在开头添加jaw注释
                    lines.insert(0, f"# {jaw_info}\n")
                
                # 写回文件
                with open(output_file_path, 'w') as f:
                    f.writelines(lines)
            except Exception as e:
                print(f"  添加jaw注释时出错: {e}")
        else:
            print(f"  警告: 无法从文件名中确定jaw信息(upper/lower)")
            print(f"  这可能导致推理失败，请考虑重命名文件以包含'upper'或'lower'关键字")
        
        print(f"成功转换为OBJ格式，保存路径: {output_file_path}")
        return output_file_path, True  # 返回保存的文件路径和是否为转换文件的标志
        
    except Exception as e:
        print(f"转换文件时出错: {e}")
        # 如果转换失败，尝试使用原始文件
        print("警告：转换失败，尝试使用原始文件")
        return input_file, False

def main():
    # 检查必要的依赖
    if not check_dependencies():
        print("请先安装缺失的依赖，然后再运行脚本。")
        return
    
    # 设置路径，获取项目根路径
    project_root = setup_paths()
    if not project_root:
        print("无法设置正确的路径，请检查项目结构。")
        return
    
    # 导入必要的库用于调用外部脚本
    import subprocess
    
    try:
        # 尝试导入模块
        from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
        from predict_utils import ScanSegmentation
        print("成功导入所需模块")
    except ImportError as e:
        print(f"导入模块失败: {e}")
        
        # 针对特定的导入错误提供更具体的解决建议
        if 'pointops_cuda' in str(e):
            print("\n特定问题: pointops_cuda模块缺失")
            print("解决方法:")
            print("1. 编译安装pointops:")
            print("   cd /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/external_libs/pointops")
            print("   python setup.py install")
            print("2. 确保您的环境中有CUDA和适当的编译工具")
        elif 'pointops' in str(e):
            print("\n特定问题: 找不到pointops模块")
            print("解决方法:")
            print("1. 检查external_libs/pointops目录是否存在")
            print("2. 手动将external_libs目录添加到Python路径")
        else:
            print("请检查以下几点:")
            print("1. ToothGroupNetwork-main目录是否存在")
            print("2. 目录结构是否正确")
            print("3. 是否已安装所有依赖")
        return
    
    # 配置路径 - 使用项目根路径构建相对路径，增强兼容性
    data_dir = os.path.join(project_root, 'Input')  # 输入数据目录
    model_dir = os.path.join(project_root, '3dteethseg', 'ckpts(new)')  # 模型目录
    save_dir = os.path.join(project_root, 'ResultJson')  # 结果保存目录
    
    # 添加转换后的OBJ文件保存目录
    converted_obj_dir = os.path.join(project_root, 'ConvertedOBJ')
    os.makedirs(converted_obj_dir, exist_ok=True)
    print(f"转换后的OBJ文件将保存在: {converted_obj_dir}")
    
    # 添加去噪后的OBJ文件保存目录
    denoised_obj_dir = os.path.join(project_root, 'DenoisedOBJ')
    os.makedirs(denoised_obj_dir, exist_ok=True)
    print(f"去噪后的OBJ文件将保存在: {denoised_obj_dir}")
    
    # 添加对齐后的OBJ文件保存目录
    aligned_meshes_dir = os.path.join(project_root, 'AlignedMeshes')
    os.makedirs(aligned_meshes_dir, exist_ok=True)
    print(f"对齐后的OBJ文件将保存在: {aligned_meshes_dir}")
    
    # 对齐脚本路径
    align_script_path = os.path.join(project_root, 'Function', 'rotate_direction.py')
    print(f"对齐脚本路径: {align_script_path}")
    
    # 检查数据目录
    if not os.path.exists(data_dir):
        print(f"警告: 数据目录不存在 - {data_dir}")
    else:
        print(f"数据目录: {data_dir}")
    
    # 模型路径
    tgnet_fps_path = os.path.join(model_dir, 'tgnet_fps.h5')
    tgnet_bdl_path = os.path.join(model_dir, 'tgnet_bdl.h5')
    
    # 检查模型文件是否存在
    if not os.path.exists(tgnet_fps_path):
        print(f"错误：找不到FPS模型文件 {tgnet_fps_path}")
        return
    if not os.path.exists(tgnet_bdl_path):
        print(f"错误：找不到BDL模型文件 {tgnet_bdl_path}")
        return
    
    print(f"找到模型文件:")
    print(f"  - FPS模型: {tgnet_fps_path}")
    print(f"  - BDL模型: {tgnet_bdl_path}")
    
    # 创建结果保存目录
    os.makedirs(save_dir, exist_ok=True)
    print(f"结果将保存到: {save_dir}")
    
    # 获取所有支持的3D模型文件（不仅限于.obj）
    supported_extensions = ['*.obj', '*.stl', '*.ply', '*.off']
    model_files = []
    for ext in supported_extensions:
        files = glob.glob(os.path.join(data_dir, ext))
        model_files.extend(files)
    
    # 去重，避免重复处理
    model_files = list(set(model_files))
    
    print(f"找到 {len(model_files)} 个支持的3D模型文件待处理")
    if not model_files:
        print(f"警告：在目录 {data_dir} 中没有找到支持的3D模型文件")
        print(f"支持的格式: {supported_extensions}")
        return
    
    # 创建推理管道和分割对象
    print("正在加载tgnet模型...")
    try:
        # 尝试在GPU上运行
        import torch
        # 检查GPU是否可用，如果可用则使用GPU，否则回退到CPU
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"将使用GPU设备: {device}")
            print(f"CUDA设备名称: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print(f"警告: 未检测到可用GPU，将使用CPU: {device}")
            print("提示: 如果您的环境中有GPU但未被检测到，请确保正确安装了CUDA和cuDNN")
        
        # 尝试加载tgnet模型
        model = make_inference_pipeline('tgnet', [tgnet_fps_path, tgnet_bdl_path])
        pred_obj = ScanSegmentation(model)
        print("模型加载成功")
    except Exception as e:
        print(f"加载模型时出错: {e}")
        import traceback
        traceback.print_exc()
        
        # 针对pointops_cuda相关错误提供更具体的解决方案
        if 'pointops_cuda' in str(e):
            print("\n解决方案:")
            print("1. 编译安装pointops CUDA扩展:")
            print("   cd /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/external_libs/pointops")
            print("   python setup.py install")
            print("2. 或者尝试修改ToothGroupNetwork代码，移除对pointops_cuda的依赖")
            print("3. 或者尝试使用其他不需要CUDA扩展的模型，如pointnet或dgcnn")
        return
    
    # 预处理所有文件
    converted_files = []
    for i, model_file in enumerate(model_files):
        print(f"预处理文件 {i+1}/{len(model_files)}: {model_file}")
        
        # 预处理文件，确保是OBJ格式，并保存到指定目录
        obj_file, is_converted = preprocess_model_file(model_file, converted_obj_dir)
        converted_files.append((obj_file, model_file))
        
    # 预处理完成后，调用去噪脚本
    print("\n预处理完成，开始调用去噪脚本...")
    try:
        # 使用subprocess调用headless_denoise.py
        denoise_script_path = os.path.join(project_root, 'Function', 'headless_denoise.py')
        result = subprocess.run(
            [sys.executable, denoise_script_path, '--all'],
            check=True,
            capture_output=True,
            text=True
        )
        print("去噪脚本执行结果:")
        print(result.stdout)
        if result.stderr:
            print("警告:", result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"去噪脚本执行失败: {e}")
        print(f"错误输出: {e.stderr}")
        print("将尝试继续使用原始转换后的文件进行分割...")
    
    # 调用方向对齐脚本
    print("\n预处理完成，开始调用方向对齐脚本...")
    try:
        # 使用subprocess调用rotate_direction.py
        # 由于rotate_direction.py已经配置了云服务器路径，我们只需要执行它
        result = subprocess.run(
            [sys.executable, align_script_path, "--all"],  # 添加--all参数
            check=True,
            capture_output=True,
            text=True
        )
        print("方向对齐脚本执行结果:")
        print(result.stdout)
        if result.stderr:
            print("警告:", result.stderr)
    except subprocess.CalledProcessError as e:
        print(f"方向对齐脚本执行失败: {e}")
        print(f"错误输出: {e.stderr}")
        print("将尝试继续使用原始转换后的文件进行分割...")
    
    # 从对齐后的目录中处理文件
    for i, (converted_file, original_file) in enumerate(converted_files):
        # 获取原始文件名（不包含路径和扩展名）
        base_name = os.path.basename(original_file).split('.')[0]
        output_file = os.path.join(save_dir, f"{base_name}_results.json")
        
        # 尝试从对齐后的目录中获取文件
        aligned_file_name = os.path.basename(converted_file)
        base_aligned_name = os.path.splitext(aligned_file_name)[0] + "_aligned.obj"
        aligned_file = os.path.join(aligned_meshes_dir, base_aligned_name)
        
        # 如果对齐后的文件存在，使用它；否则使用原始转换文件
        if os.path.exists(aligned_file):
            segmentation_file = aligned_file
            print(f"处理文件 {i+1}/{len(converted_files)}: 使用对齐后的文件 {base_aligned_name}")
        else:
            segmentation_file = converted_file
            print(f"警告: 对齐后的文件不存在 {aligned_file}, 将使用原始转换文件 {aligned_file_name}")
        
        try:
            # 执行分割
            print(f"正在对文件进行分割: {os.path.basename(segmentation_file)}")
            pred_obj.process(segmentation_file, output_file)
            print(f"成功保存结果到: {output_file}")
        except Exception as e:
            print(f"处理文件时出错: {original_file}")
            print(f"错误信息: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("所有文件处理完成！")
    print(f"转换后的OBJ文件保存在: {converted_obj_dir}")
    print(f"对齐后的OBJ文件保存在: {aligned_meshes_dir}")
    print(f"分割结果保存在: {save_dir}")
    
    # 直接在命令行界面输出Linux指令
    print("\n===== Linux运行指令 =====")
    
    # 为每个处理过的文件生成命令
    for converted_file, original_file in converted_files:
        base_name = os.path.basename(original_file).split('.')[0]
        json_output = os.path.join(save_dir, f"{base_name}_results.json")
        
        # 尝试从对齐后的目录中获取文件
        aligned_file_name = os.path.basename(converted_file)
        base_aligned_name = os.path.splitext(aligned_file_name)[0] + "_aligned.obj"
        aligned_file = os.path.join(aligned_meshes_dir, base_aligned_name)
        
        # 构建云服务器上的路径
        cloud_aligned_mesh = f"/root/autodl-tmp/zac/ToothSeg/AlignedMeshes/{base_aligned_name}"
        cloud_json_path = f"/root/autodl-tmp/zac/ToothSeg/ResultJson/{base_name}_results.json"
        cloud_input_file = f"/root/autodl-tmp/zac/ToothSeg/Input/{os.path.basename(original_file)}"
        cloud_output_ply = f"/root/autodl-tmp/zac/ToothSeg/{base_name}_colored_model.ply"
        
        # 生成可视化命令
        visualize_cmd = f"python /root/autodl-tmp/zac/ToothSeg/ToothGroupNetwork-main/simple_tooth_visualize.py \\\n  --mesh_path \"{cloud_aligned_mesh}\" \\\n  --pred_json_path \"{cloud_json_path}\" \\\n  --output_file \"{cloud_output_ply}\""
        
        # 生成投影命令 (设置更高的分辨率)
        projection_cmd = f"python /root/autodl-tmp/zac/ToothSeg/Function/generate_surface.py --mesh_path \"{cloud_aligned_mesh}\" --json_path \"{cloud_json_path}\" --dpi 600"
        
        # 如果JSON结果文件存在，显示命令
        if os.path.exists(json_output):
            print(f"\n为文件 {base_name} 生成的命令:")
            print(f"可视化命令:")
            print(visualize_cmd)
            print(f"\n投影命令:")
            print(projection_cmd)
            print("=" * 50)

if __name__ == "__main__":
    main()