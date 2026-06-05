import glob
import json
import os
import numpy as np
import traceback


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


class ScanSegmentation():  # SegmentationAlgorithm is not inherited in this class anymore
    def __init__(self, model, default_jaw=None):
        """
        Write your own input validators here
        Initialize your model etc.
        """
        self.chl_pipeline = model
        if default_jaw not in (None, "upper", "lower"):
            raise ValueError("default_jaw must be 'upper', 'lower', or None")
        self.default_jaw = default_jaw

        #self.model = load_model()
        #sef.device = "cuda"

        pass

    @staticmethod
    def load_input(input_dir):
        """
        Read from /input/
        Check https://grand-challenge.org/algorithms/interfaces/
        """

        # iterate over files in input_dir, assuming only 1 file available
        inputs = glob.glob(f'{input_dir}/*.obj')
        print("scan to process:", inputs)
        return inputs

    @staticmethod
    def write_output(labels, instances, jaw, output_path):
        """
        Write to /output/dental-labels.json your predicted labels and instances
        Check https://grand-challenge.org/components/interfaces/outputs/
        """
        pred_output = {'id_patient': "",
                       'jaw': jaw,
                       'labels': labels,
                       'instances': instances
                       }

        # just for testing
        #with open('./test/test_local/expected_output.json', 'w') as fp:
        with open(output_path, 'w') as fp:
            json.dump(pred_output, fp, cls=NpEncoder)

        return

    @staticmethod
    def get_jaw(scan_path):
        try:
            # 从文件名中直接搜索关键字（更可靠的方法）
            filename = os.path.basename(scan_path).lower()
            if "upper" in filename:
                return "upper"
            elif "lower" in filename:
                return "lower"
            
            # 如果文件名中没有明确的关键字，尝试从文件名结构中提取
            try:
                # 尝试下划线分割（原始方法）
                _, jaw_part = os.path.basename(scan_path).split('.')[0].split('_', 1)
                if "upper" in jaw_part.lower():
                    return "upper"
                elif "lower" in jaw_part.lower():
                    return "lower"
            except:
                pass
                
            # 尝试从文件的第一行读取jaw信息（注释行）
            try:
                with open(scan_path, 'r') as f:
                    first_line = f.readline().strip()
                    if first_line.startswith('#'):
                        jaw_part = first_line[1:].strip().lower()
                        if "upper" in jaw_part:
                            return "upper"
                        elif "lower" in jaw_part:
                            return "lower"
            except Exception as e:
                print(f"从文件注释中读取jaw信息时出错: {e}")
                
        except Exception as e:
            print(f"获取jaw信息时出错: {e}")
            print(traceback.format_exc())
        
        # 如果所有方法都失败，返回None
        return None

    def predict(self, inputs):
        """
        Your algorithm goes here
        """

        try:
            assert len(inputs) == 1, f"Expected only one path in inputs, got {len(inputs)}"
        except AssertionError as e:
            raise Exception(e.args)
        scan_path = inputs[0]
        #print(f"loading scan : {scan_path}")
        # read input 3D scan .obj
        try:
            # you can use trimesh or other any loader we keep the same order
            #mesh = trimesh.load(scan_path, process=False)
            pred_result = self.chl_pipeline(scan_path)
            jaw = self.get_jaw(scan_path)
            if jaw is None and self.default_jaw is not None:
                jaw = self.default_jaw
                print(
                    f"warning: 文件名未包含 upper/lower，"
                    f"使用默认颌型: {self.default_jaw}"
                )
            if jaw == "lower":
                pred_result["sem"][pred_result["sem"]>0] += 20
            elif jaw=="upper":
                pass
            else:
                raise Exception(
                    "jaw name error: 文件名需包含 upper/lower，"
                    "或在创建 ScanSegmentation 时设置 default_jaw"
                )
            print("jaw processed is:", jaw)
        except Exception as e:
            print(str(e))
            print(traceback.format_exc())
            raise
        # preprocessing if needed
        # prep_data = preprocess_function(mesh)
        # inference data here
        # labels, instances = self.model(mesh, jaw=None)

        # extract number of vertices from mesh
        nb_vertices = pred_result["sem"].shape[0]

        # just for testing : generate dummy output instances and labels
        instances = pred_result["ins"].astype(int).tolist()
        labels = pred_result["sem"].astype(int).tolist()

        try:
            assert (len(labels) == len(instances) and len(labels) == nb_vertices),\
                "length of output labels and output instances should be equal"
        except AssertionError as e:
            raise Exception(e.args)

        return labels, instances, jaw

    def process(self, input_path, output_path):
        """
        Read input from /input, process with your algorithm and write to /output
        assumption /input contains only 1 file
        """
        #input = self.load_input(input_dir='./test/test_local')
        labels, instances, jaw = self.predict([input_path])
        self.write_output(labels=labels, instances=instances, jaw=jaw, output_path=output_path)
