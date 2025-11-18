#!/usr/bin/env python3
"""
GEMeX 模型推理脚本
用法:
    python run_gemex_infer.py \
        --model-path /path/to/GEMeX-VQA-Model-Simple \
        --image /path/to/image.png \
        --question "请描述这张图片的主要异常。"
"""
import argparse
import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor
from llava import LlavaLlamaForCausalLM
from llava.conversation import conv_templates, SeparatorStyle

# 定义特殊token
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"


def load_model(model_path, num_gpus=1):
    """加载模型和tokenizer"""
    if num_gpus == 1:
        kwargs = {}
    else:
        kwargs = {
            "device_map": "auto",
            "max_memory": {i: "13GiB" for i in range(num_gpus)},
        }

    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    
    print(f"Loading model from {model_path}...")
    model = LlavaLlamaForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True, 
        **kwargs
    )

    print("Loading image processor...")
    from transformers import CLIPImageProcessor, CLIPVisionModel
    image_processor = CLIPImageProcessor.from_pretrained(
        model.config.mm_vision_tower, 
        torch_dtype=torch.float16
    )

    # 添加特殊token
    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    # 处理vision tower
    vision_tower = model.model.vision_tower[0]
    if vision_tower.device.type == 'meta':
        vision_tower = CLIPVisionModel.from_pretrained(
            vision_tower.config._name_or_path, 
            torch_dtype=torch.float16, 
            low_cpu_mem_usage=True
        ).cuda()
        model.model.vision_tower[0] = vision_tower
    else:
        vision_tower.to(device='cuda', dtype=torch.float16)
    
    vision_config = vision_tower.config
    vision_config.im_patch_token = tokenizer.convert_tokens_to_ids([DEFAULT_IMAGE_PATCH_TOKEN])[0]
    vision_config.use_im_start_end = mm_use_im_start_end
    if mm_use_im_start_end:
        vision_config.im_start_token, vision_config.im_end_token = tokenizer.convert_tokens_to_ids(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN]
        )

    if num_gpus == 1:
        model.cuda()
    
    model.eval()
    
    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len


def process_image(image_path, image_processor, keep_aspect_ratio=False):
    """处理图像，返回处理后的tensor和token长度"""
    image = Image.open(image_path).convert('RGB')
    
    if keep_aspect_ratio:
        max_hw, min_hw = max(image.size), min(image.size)
        aspect_ratio = max_hw / min_hw
        max_len, min_len = 448, 224
        shortest_edge = int(min(max_len / aspect_ratio, min_len))
        image_tensor = image_processor.preprocess(
            image, 
            return_tensors='pt', 
            do_center_crop=False, 
            size={"shortest_edge": shortest_edge}
        )['pixel_values'][0]
        # 计算token长度: (H//14) * (W//14)
        cur_token_len = (image_tensor.shape[1]//14) * (image_tensor.shape[2]//14)
    else:
        image_tensor = image_processor(image, return_tensors='pt')['pixel_values'][0]
        cur_token_len = 256  # 默认值，与model_worker.py一致
    
    image_tensor = image_tensor.unsqueeze(0).half().cuda()
    return image_tensor, cur_token_len


@torch.inference_mode()
def generate_response(model, tokenizer, image_processor, image_path, question, 
                     temperature=0.2, max_new_tokens=512, keep_aspect_ratio=False):
    """生成回答"""
    # 处理图像
    image_tensor, cur_token_len = process_image(image_path, image_processor, keep_aspect_ratio)
    
    # 构建对话
    conv = conv_templates["multimodal"].copy()
    
    # 确保问题中包含 <image> token
    if DEFAULT_IMAGE_TOKEN not in question:
        question = question + '\n' + DEFAULT_IMAGE_TOKEN
    
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    
    # 处理prompt中的image token
    image_token_count = prompt.count(DEFAULT_IMAGE_TOKEN)
    if image_token_count > 0:
        replace_token = DEFAULT_IMAGE_PATCH_TOKEN * cur_token_len
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        if mm_use_im_start_end:
            replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
        
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token, 1)
    
    # Tokenize
    input_ids = tokenizer(prompt).input_ids
    input_ids = torch.as_tensor([input_ids]).cuda()
    
    # 设置 stop token（使用对话模板的分隔符）
    stop_str = conv.sep if conv.sep_style == SeparatorStyle.SINGLE else conv.sep2
    stop_token_ids = []
    if stop_str:
        # 将 stop_str 转换为 token ids
        stop_token_ids = tokenizer.encode(stop_str, add_special_tokens=False)
        # 如果 stop_str 是单个 token，直接使用
        if len(stop_token_ids) == 1:
            stop_token_ids = [stop_token_ids[0]]
        else:
            # 对于多 token 的 stop_str，使用 eos_token_id
            stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else []
    
    # 生成
    print("Generating response...")
    output_ids = model.generate(
        input_ids=input_ids,
        images=image_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 1e-4,
        eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id else None,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id else tokenizer.eos_token_id,
    )
    
    # 解码输出（只解码新生成的部分）
    input_length = input_ids.shape[1]
    generated_ids = output_ids[0][input_length:]
    output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    # 清理输出：移除 stop token 和特殊字符
    if stop_str and stop_str in output:
        output = output[:output.find(stop_str)]
    
    # 移除特殊 token
    special_tokens = [
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_IMAGE_PATCH_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IM_END_TOKEN,
        "<im_patch>",
        "<im_start>",
        "<im_end>",
        "<image>",
    ]
    for token in special_tokens:
        output = output.replace(token, "")
    
    # 移除对话模板相关的前缀
    output = output.replace("###Assistant:", "").replace("### Assistant:", "")
    output = output.replace("###Human:", "").replace("### Human:", "")
    output = output.replace("###", "")
    
    # 清理多余空白
    response = output.strip()
    
    return response


def main():
    parser = argparse.ArgumentParser(description="GEMeX 模型推理脚本", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", type=str, required=True,
                       help="模型权重路径 (例如: /path/to/GEMeX-VQA-Model-Simple)")
    parser.add_argument("--image", type=str, required=True,
                       help="输入图像路径")
    parser.add_argument("--question", type=str, default="请描述这张图片。",
                       help="问题文本 (默认: '请描述这张图片。')")
    parser.add_argument("--temperature", type=float, default=0.2,
                       help="生成温度 (默认: 0.2)")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                       help="最大生成token数 (默认: 512)")
    parser.add_argument("--num-gpus", type=int, default=1,
                       help="使用的GPU数量 (默认: 1)")
    parser.add_argument("--keep-aspect-ratio", action="store_true",
                       help="保持图像宽高比")
    
    args = parser.parse_args()
    
    # 验证参数
    import os
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型路径不存在: {args.model_path}")
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"图像文件不存在: {args.image}")
    
    # 加载模型
    tokenizer, model, image_processor, context_len = load_model(
        args.model_path, 
        num_gpus=args.num_gpus
    )
    
    # 生成回答
    response = generate_response(
        model, 
        tokenizer, 
        image_processor, 
        args.image, 
        args.question,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        keep_aspect_ratio=args.keep_aspect_ratio
    )
    
    # 输出结果
    print("\n" + "="*50)
    print("问题:", args.question)
    print("回答:", response)
    print("="*50 + "\n")


if __name__ == "__main__":
    main()

