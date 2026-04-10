import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from ultralytics import YOLO
import torch
import os


def train_FLIR(
    model_config='ultralytics/cfg/models/v8/yolov8-flir.yaml',
    data_config='ultralytics/cfg/datasets/flir.yaml',
    epochs=200,
    batch_size=4,
    imgsz=640,
    device='0',
    project='runs/flir_fusion',
    name='flir_triple_fusion',
    resume=False,
    amp=False,
):


    # 检查CUDA
    if torch.cuda.is_available():
        print(f"\nCUDA: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        device = 'cpu'

    # 加载模型
    print("\n正在加载模型...")
    if resume and os.path.exists(f'{project}/{name}/weights/last.pt'):
        print(f"从检查点恢复: {project}/{name}/weights/last.pt")
        model = YOLO(f'{project}/{name}/weights/last.pt')
    else:
        print(f"从配置创建新模型: {model_config}")
        model = YOLO(model_config)


    # 将数据集配置路径解析为绝对路径，确保 Ultralytics 路径解析正确
    data_config_abs = str(Path(data_config).resolve())

    train_args = {
        'data': data_config_abs,
        'epochs': epochs,
        'batch': batch_size,
        'imgsz': imgsz,
        'device': device,
        'project': project,
        'name': name,
        'exist_ok': True,

        # 与基线一致的设置
        'pretrained': False,
        'amp': amp,
        'workers': 0,
        'patience': 0,
        'resume': resume,

    }



    try:
        results = model.train(**train_args)

        print("\n" + "=" * 80)
        print("训练完成！")
        print("=" * 80)
        print(f"\n最佳权重: {project}/{name}/weights/best.pt")
        print(f"最后权重: {project}/{name}/weights/last.pt")

        if hasattr(results, 'results_dict'):
            print("\n最终性能指标:")
            metrics = results.results_dict
            if 'metrics/mAP50(B)' in metrics:
                mAP50 = metrics['metrics/mAP50(B)']
                print(f"  mAP@0.5: {mAP50:.4f}")
            if 'metrics/mAP50-95(B)' in metrics:
                print(f"  mAP@0.5:0.95: {metrics['metrics/mAP50-95(B)']:.4f}")

        return results

    except KeyboardInterrupt:
        print("\n\n训练被中断")
        print(f"可以使用 resume=True 继续训练")
        return None

    except Exception as e:
        print(f"\n\n训练错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='三模块融合训练')
    parser.add_argument('--model', type=str,
                        default='ultralytics/cfg/models/v8/yolov8-flir.yaml',
                        help='模型配置文件')
    parser.add_argument('--data', type=str,
                        default='ultralytics/cfg/datasets/flir.yaml',
                        help='数据集配置文件')
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=4,
                        help='批大小')
    parser.add_argument('--device', type=str, default='0',
                        help='GPU设备')
    parser.add_argument('--name', type=str, default='flir_triple_fusion',
                        help='实验名称')
    parser.add_argument('--resume', action='store_true',
                        help='恢复训练')
    parser.add_argument('--amp', action='store_true',
                        help='启用混合精度训练')

    args = parser.parse_args()

    train_FLIR(
        model_config=args.model,
        data_config=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        device=args.device,
        name=args.name,
        resume=args.resume,
        amp=args.amp,
    )
