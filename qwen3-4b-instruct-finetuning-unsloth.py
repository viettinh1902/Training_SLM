import os
import click
import yaml
import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, get_chat_template
# Import SFTConfig thay vì TrainingArguments
from trl import SFTTrainer, SFTConfig
from peft import PeftModel
from unsloth import FastLanguageModel

# Tắt tất cả FlashAttention / xformers kernels → fallback native attention
# FastLanguageModel.use_safe_mode = True


@click.command()
@click.option('--config', default='config.yaml', help='Path to config file')
def main(config):
    """
    Script training Qwen cho Hành chính công & Function Calling (Updated SFTConfig)
    """
    # 1. Load Config
    print(f"--> Loading configuration from: {config}")
    with open(config, "r", encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 2. Load Model & Tokenizer
    print(f"--> Loading Model: {cfg['model']['name']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg['model']['name'],
        max_seq_length=cfg['model']['max_seq_length'],
        dtype=None,
        load_in_4bit=cfg['model']['load_in_4bit']
    )

    # Cấu hình LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg['lora']['r'],
        target_modules=cfg['lora']['target_modules'],
        lora_alpha=cfg['lora']['r'] * cfg['lora']['alpha_multiplier'],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # 3. Setup Tokenizer Template
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="qwen-2.5",
        mapping={"role": "from", "content": "value", "user": "user", "assistant": "assistant"}
    )

    def formatting_prompts_func(examples):
        convos = examples["conversations"]
        texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in convos]
        return {"text": texts}

    # 4. Prepare Data
    data_file = cfg['data']['dataset_path']
    print(f"--> Loading Local Dataset: {data_file}")

    try:
        dataset = load_dataset("json", data_files=data_file, split="train")
    except Exception as e:
        print(f"LỖI: Không đọc được file data tại {data_file}. Chi tiết: {e}")
        return

    dataset = dataset.map(formatting_prompts_func, batched=True)

    # 5. Setup Trainer với SFTConfig (ĐÚNG CHUẨN MỚI)
    print("--> Initializing SFTTrainer with SFTConfig...")

    sft_config = SFTConfig(
        output_dir=cfg['sft']['output_dir'],

        # --- Các tham số Data (Đã chuyển vào trong Config) ---
        dataset_text_field="text",
        dataset_num_proc=2,
        max_length=cfg['model']['max_seq_length'],  # SFTConfig dùng 'max_length' thay vì 'max_seq_length'
        packing=False,  # Tắt packing để tránh lỗi padding với data hội thoại ngắn

        # --- Các tham số Training ---
        per_device_train_batch_size=cfg['sft']['batch_size'],
        gradient_accumulation_steps=cfg['sft']['gradient_accumulation_steps'],
        warmup_steps=cfg['sft']['warmup_steps'],
        num_train_epochs=cfg['sft']['num_train_epochs'],
        learning_rate=float(cfg['sft']['learning_rate']),
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=sft_config,  # Truyền toàn bộ config vào đây
    )

    # 6. Start Training
    print("--> Starting Training...")
    resume_ckpt = cfg['sft']['resume_from_checkpoint']

    if resume_ckpt and resume_ckpt != "null":
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        trainer.train()

    # 7. Save Model
    save_path = cfg['sft']['output_dir']

    os.makedirs(save_path, exist_ok=True)
    print(f"--> Saving model to: {save_path}")


    model.base_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print("DONE! Training hoàn tất.")


if __name__ == '__main__':
    main()