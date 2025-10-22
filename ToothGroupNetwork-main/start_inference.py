import sys
import os
sys.path.append(os.getcwd())
from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
from glob import glob
import argparse
from predict_utils import ScanSegmentation

parser = argparse.ArgumentParser(description='Inference models')
parser.add_argument('--input_dir_path', default="../Input", type=str, help = "input directory path.")
parser.add_argument('--model_name', type=str, default="tgnet", help = "model name. list: tsegnet | tgnet | pointnet | pointnetpp | dgcnn | pointtransformer")
parser.add_argument('--checkpoint_path', default="../../3dteethseg/ckpts(new)/tgnet_fps" ,type=str,help = "checkpoint path.")
parser.add_argument('--checkpoint_path_bdl', default="../../3dteethseg/ckpts(new)/tgnet_bdl" ,type=str,help = "checkpoint path(for tgnet_bdl).")
args = parser.parse_args()

# 获取Input目录下的所有文件（支持多种格式）
input_files = []
for file_ext in ['*.obj', '*.stl', '*.ply', '*.off']:
    input_files.extend(glob(os.path.join(args.input_dir_path, file_ext)))

# 确保ConvertedOBJ和ResultJson目录存在
os.makedirs("../ConvertedOBJ", exist_ok=True)
os.makedirs("../ResultJson", exist_ok=True)

pred_obj = ScanSegmentation(make_inference_pipeline(args.model_name, [args.checkpoint_path+".h5", args.checkpoint_path_bdl+".h5"]))

for i, input_file in enumerate(input_files):
    print(f"Processing: {i}: {input_file}")
    # 处理文件，转换为OBJ并保存在ConvertedOBJ目录
    converted_obj_path = pred_obj.convert_to_obj(input_file)
    if converted_obj_path:
        # 生成输出文件名，保存到ResultJson目录
        base_name = os.path.basename(input_file).split(".")[0]
        output_json_path = os.path.join("../ResultJson", f"{base_name}_results.json")
        pred_obj.process(converted_obj_path, output_json_path)