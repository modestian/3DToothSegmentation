import cv2
import numpy as np
import os
import argparse
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt

# 设置中文字体支持
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
except:
    print("警告: 无法设置中文字体，可能影响中文显示")

# 定义不同的去噪和增强方法
def denoise_gaussian(image, kernel_size=5, sigma=1.5):
    """使用高斯滤波进行去噪"""
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

def denoise_median(image, kernel_size=5):
    """使用中值滤波进行去噪"""
    return cv2.medianBlur(image, kernel_size)

def denoise_bilateral(image, d=9, sigma_color=75, sigma_space=75):
    """使用双边滤波进行去噪，保留边缘"""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

def denoise_nl_means(image, h=10, templateWindowSize=7, searchWindowSize=21):
    """使用非局部均值去噪，效果更好但速度较慢"""
    if len(image.shape) == 3:
        # 彩色图像
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, templateWindowSize, searchWindowSize)
    else:
        # 灰度图像
        return cv2.fastNlMeansDenoising(image, None, h, templateWindowSize, searchWindowSize)

def enhance_contrast(image, factor=1.5):
    """增强图像对比度"""
    if len(image.shape) == 3:
        # 彩色图像
        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        # 灰度图像
        img_pil = Image.fromarray(image)
    
    enhancer = ImageEnhance.Contrast(img_pil)
    enhanced_img = enhancer.enhance(factor)
    
    if len(image.shape) == 3:
        return cv2.cvtColor(np.array(enhanced_img), cv2.COLOR_RGB2BGR)
    else:
        return np.array(enhanced_img)

def enhance_sharpness(image, factor=1.5):
    """增强图像锐度"""
    # 锐化卷积核
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    return cv2.filter2D(image, -1, kernel)

def combined_denoising_enhancement(image, method='auto', **kwargs):
    """组合多种去噪和增强方法"""
    # 根据图像特性自动选择合适的去噪方法
    if method == 'auto':
        # 简单的自动选择逻辑：如果图像较暗或对比度低，优先使用双边滤波保留细节
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        
        # 根据图像特性选择去噪方法
        if mean_val < 100 or std_val < 40:  # 暗图像或低对比度图像
            print("检测到暗图像或低对比度图像，使用双边滤波保留细节")
            denoised = denoise_bilateral(image)
        else:
            print("使用非局部均值去噪，效果更佳")
            denoised = denoise_nl_means(image)
    else:
        # 根据用户选择的方法进行去噪
        if method == 'gaussian':
            denoised = denoise_gaussian(image, kwargs.get('kernel_size', 5), kwargs.get('sigma', 1.5))
        elif method == 'median':
            denoised = denoise_median(image, kwargs.get('kernel_size', 5))
        elif method == 'bilateral':
            denoised = denoise_bilateral(image, kwargs.get('d', 9), kwargs.get('sigma_color', 75), kwargs.get('sigma_space', 75))
        elif method == 'nl_means':
            denoised = denoise_nl_means(image, kwargs.get('h', 10), kwargs.get('templateWindowSize', 7), kwargs.get('searchWindowSize', 21))
        else:
            raise ValueError(f"不支持的去噪方法: {method}")
    
    # 增强对比度和锐度
    enhanced = enhance_contrast(denoised, kwargs.get('contrast_factor', 1.3))
    enhanced = enhance_sharpness(enhanced)
    
    return enhanced

def process_image(input_path, output_path, method='auto', **kwargs):
    """处理单张图像"""
    print(f"处理图像: {input_path}")
    
    # 读取图像
    image = cv2.imread(input_path)
    if image is None:
        print(f"错误: 无法读取图像 {input_path}")
        return False
    
    # 应用去噪和增强
    try:
        result = combined_denoising_enhancement(image, method, **kwargs)
        
        # 保存结果
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, result)
        print(f"处理完成，保存到: {output_path}")
        return True
    except Exception as e:
        print(f"处理图像时出错: {str(e)}")
        return False

def process_directory(input_dir, output_dir, method='auto', **kwargs):
    """处理目录中的所有图像"""
    # 支持的图像格式
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取目录中所有支持的图像文件
    image_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(supported_formats):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"警告: 在目录 {input_dir} 中未找到支持的图像文件")
        return 0
    
    print(f"找到 {len(image_files)} 个图像文件待处理")
    success_count = 0
    
    # 处理每个图像
    for i, image_path in enumerate(image_files, 1):
        print(f"处理文件 {i}/{len(image_files)}")
        
        # 构建输出文件路径
        relative_path = os.path.relpath(image_path, input_dir)
        output_path = os.path.join(output_dir, relative_path)
        
        # 处理图像
        if process_image(image_path, output_path, method, **kwargs):
            success_count += 1
    
    print(f"处理完成，成功处理 {success_count}/{len(image_files)} 个图像")
    return success_count

def show_comparison(original, processed, title="原图 vs 处理后"):
    """显示原图和处理后的图像对比"""
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    if len(original.shape) == 3:
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(original, cmap='gray')
    plt.title('原图')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    if len(processed.shape) == 3:
        plt.imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(processed, cmap='gray')
    plt.title('处理后')
    plt.axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='图像去噪和增强工具')
    parser.add_argument('--input', '-i', required=True, help='输入图像文件或目录路径')
    parser.add_argument('--output', '-o', default=None, help='输出图像文件或目录路径')
    parser.add_argument('--method', '-m', default='auto', 
                        choices=['auto', 'gaussian', 'median', 'bilateral', 'nl_means'],
                        help='去噪方法')
    parser.add_argument('--preview', '-p', action='store_true', help='显示处理前后的对比图像')
    parser.add_argument('--contrast_factor', type=float, default=1.3, help='对比度增强因子')
    parser.add_argument('--kernel_size', type=int, default=5, help='高斯滤波和中值滤波的核大小')
    parser.add_argument('--sigma', type=float, default=1.5, help='高斯滤波的sigma值')
    parser.add_argument('--d', type=int, default=9, help='双边滤波的d值')
    parser.add_argument('--sigma_color', type=float, default=75, help='双边滤波的sigma_color值')
    parser.add_argument('--sigma_space', type=float, default=75, help='双边滤波的sigma_space值')
    
    args = parser.parse_args()
    
    # 从参数字典中提取kwargs
    kwargs = vars(args)
    # 移除不需要的参数
    kwargs.pop('input')
    kwargs.pop('output')
    kwargs.pop('method')
    kwargs.pop('preview')
    
    # 处理输入和输出路径
    input_path = args.input
    
    # 如果未指定输出路径，自动生成
    if args.output is None:
        if os.path.isfile(input_path):
            # 单文件处理
            base_name, ext = os.path.splitext(input_path)
            output_path = f"{base_name}_denoised{ext}"
        else:
            # 目录处理
            output_path = input_path + "_denoised"
    else:
        output_path = args.output
    
    # 处理单文件
    if os.path.isfile(input_path):
        # 检查文件格式
        if not input_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')):
            print(f"错误: 不支持的文件格式 {input_path}")
            return
        
        # 处理图像
        process_image(input_path, output_path, args.method, **kwargs)
        
        # 如果需要预览，显示对比图
        if args.preview:
            original = cv2.imread(input_path)
            processed = cv2.imread(output_path)
            if original is not None and processed is not None:
                show_comparison(original, processed)
    
    # 处理目录
    elif os.path.isdir(input_path):
        process_directory(input_path, output_path, args.method, **kwargs)
    
    else:
        print(f"错误: 输入路径不存在 {input_path}")

# 创建交互式菜单函数
def show_denoising_menu():
    """显示去噪方法选择菜单并返回用户选择"""
    print("\n===== 图像去噪方法选择 =====")
    print("1. 自动选择 (根据图像特性自动选择最佳方法)")
    print("2. 高斯滤波 (Gaussian) - 适合去除高斯噪声，计算速度快")
    print("3. 中值滤波 (Median) - 适合去除椒盐噪声，保留边缘较好")
    print("4. 双边滤波 (Bilateral) - 去噪同时保留边缘细节，效果好")
    print("5. 非局部均值 (NL-Means) - 去噪效果最佳，但处理速度较慢")
    print("=============================")
    
    # 映射字典
    method_map = {
        '1': 'auto',
        '2': 'gaussian',
        '3': 'median',
        '4': 'bilateral',
        '5': 'nl_means'
    }
    
    while True:
        choice = input("请输入您选择的去噪方法编号 (1-5): ")
        if choice in method_map:
            selected_method = method_map[choice]
            print(f"\n您选择了: {get_method_name(selected_method)}")
            return selected_method
        else:
            print("错误: 请输入有效的编号 (1-5)")

def get_method_name(method):
    """获取去噪方法的中文名称"""
    name_map = {
        'auto': '自动选择',
        'gaussian': '高斯滤波 (Gaussian)',
        'median': '中值滤波 (Median)',
        'bilateral': '双边滤波 (Bilateral)',
        'nl_means': '非局部均值 (NL-Means)'
    }
    return name_map.get(method, method)

# 针对云服务器环境的默认处理函数
def process_jaw_plane_images(input_dir='/root/autodl-tmp/zac/ToothSeg/JawPlaneOutput', 
                           output_dir='/root/autodl-tmp/zac/ToothSeg/JawPlaneOutput_denoised',
                           method=None, interactive=True):
    """
    专门用于处理JawPlaneOutput目录中的图像
    这是一个便捷函数，可以在脚本中直接调用或作为默认处理入口
    
    参数:
    - input_dir: 输入目录路径
    - output_dir: 输出目录路径
    - method: 去噪方法，如果为None且interactive为True，则显示交互式菜单
    - interactive: 是否显示交互式菜单
    """
    # 如果没有指定方法且开启了交互式模式，则显示菜单
    if method is None and interactive:
        method = show_denoising_menu()
    
    # 如果仍然没有方法，使用默认的auto
    if method is None:
        method = 'auto'
    
    print(f"开始处理颌平面图像，输入目录: {input_dir}")
    print(f"使用去噪方法: {get_method_name(method)}")
    success_count = process_directory(input_dir, output_dir, method)
    print(f"颌平面图像处理完成，输出目录: {output_dir}")
    return success_count

if __name__ == "__main__":
    # 检查命令行参数
    import sys
    if len(sys.argv) > 1:
        # 如果有命令行参数，使用命令行模式
        main()
    else:
        # 否则使用交互式方式处理颌平面图像
        print("欢迎使用图像去噪增强工具！")
        print("您可以通过交互式菜单选择不同的去噪方法。")
        process_jaw_plane_images(interactive=True)