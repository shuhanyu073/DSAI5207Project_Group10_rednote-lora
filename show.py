import gradio as gr
import torch
import time
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ============================================================================
# Configure logging
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration section (modify according to actual paths)
# ============================================================================
BASE_MODEL_PATH = "/root/autodl-tmp/DeepSeek-R1-Distill-Qwen-7B"
LORA_ADAPTER_PATH = "/root/autodl-tmp/deepseek/fine-tuning/output/deepseek_qwen/checkpoint-500"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.05

EXAMPLE_PROMPTS = [
    "为以下产品写一篇小红书风格营销文案：南京旅游攻略[话题] 南京探店[话题]",
    "为以下产品写一篇小红书风格营销文案：弟弟崽15个月了，从小到大因为亲喂的原因",
    "为以下产品写一篇小红书风格营销文案：❗️低脂低卡 ‼️燕麦麸酸奶杯‍♀️外壳",
    "为以下产品写一篇小红书风格营销文案：深圳探店 深圳吃喝玩乐",
    "为以下产品写一篇小红书风格营销文案：这本小说太上头了 书荒焦虑求推荐",
]

# ============================================================================
# Model loading (load once only)
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

logger.info("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(LORA_ADAPTER_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

logger.info("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map="auto",
    dtype=torch.bfloat16,
)

logger.info("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
model.eval()
logger.info("✅ Model loaded, service is ready!")

# ============================================================================
# Generation function (with enhanced logging)
# ============================================================================
def generate_text(prompt, max_tokens, temperature, top_p, repetition_penalty):
    if not prompt.strip():
        logger.warning("Received empty prompt, returning hint message")
        return "Please enter a prompt."

    start_time = time.time()
    logger.info("=" * 60)
    logger.info(f"Received generation request, prompt length: {len(prompt)} characters")
    logger.info(f"Generation parameters: max_tokens={max_tokens}, temperature={temperature}, top_p={top_p}, rep_penalty={repetition_penalty}")

    # Build conversation format
    messages = [{"role": "user", "content": prompt}]
    full_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
    input_token_count = inputs.input_ids.shape[1]
    logger.info(f"Input token count: {input_token_count}")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
    generated = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    elapsed = time.time() - start_time
    logger.info(f"Generation completed, output token count: {len(generated_tokens)}, time elapsed: {elapsed:.2f} seconds")
    logger.info(f"Generated result preview: {generated[:100]}..." if len(generated) > 100 else f"Generated result: {generated}")
    logger.info("=" * 60)

    return generated

# ============================================================================
# Interface design (compatible with newer Gradio versions)
# ============================================================================
with gr.Blocks(title="Xiaohongshu Copywriting Assistant") as demo:
    gr.Markdown("""
    # 📕 Xiaohongshu Copywriting AI Assistant
    Fine-tuned based on **DeepSeek‑R1‑Distill‑Qwen‑7B**. Enter your requirements or keywords to generate Xiaohongshu-style copy with one click.
    """)

    with gr.Row(equal_height=False):
        # Left input area
        with gr.Column(scale=2, min_width=300):
            prompt_input = gr.Textbox(
                label="✏️ Prompt",
                placeholder="Example: Write a Xiaohongshu post about traveling in Nanjing, include emojis and trending hashtags",
                lines=6,
                elem_id="prompt-box",
            )
            with gr.Row():
                submit_btn = gr.Button("🚀 Generate Copy", variant="primary", size="lg")
                clear_btn = gr.Button("🧹 Clear", size="lg")

            gr.Examples(
                examples=EXAMPLE_PROMPTS,
                inputs=prompt_input,
                label="📌 Click an example to fill quickly",
                examples_per_page=5,
            )

        # Right output area
        with gr.Column(scale=3, min_width=400):
            output_text = gr.Textbox(
                label="📄 Generated Result",
                lines=18,
                interactive=False,
                elem_id="output-box",
                # show_copy_button removed; copy button is displayed by default in newer Gradio
            )

    with gr.Accordion("⚙️ Advanced Generation Parameters", open=False):
        with gr.Row():
            max_tokens_slider = gr.Slider(
                minimum=64, maximum=1024, value=MAX_NEW_TOKENS, step=32,
                label="Max generation length (tokens)"
            )
            temperature_slider = gr.Slider(
                minimum=0.1, maximum=2.0, value=TEMPERATURE, step=0.05,
                label="Temperature"
            )
        with gr.Row():
            top_p_slider = gr.Slider(
                minimum=0.1, maximum=1.0, value=TOP_P, step=0.05,
                label="Top‑p (nucleus sampling)"
            )
            rep_penalty_slider = gr.Slider(
                minimum=1.0, maximum=1.5, value=REPETITION_PENALTY, step=0.01,
                label="Repetition penalty"
            )

    # Bind events
    submit_btn.click(
        fn=generate_text,
        inputs=[prompt_input, max_tokens_slider, temperature_slider, top_p_slider, rep_penalty_slider],
        outputs=output_text,
    )

    clear_btn.click(
        fn=lambda: ("", ""),
        outputs=[prompt_input, output_text],
    )

# ============================================================================
# Launch service (theme and css moved here)
# ============================================================================
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=6006,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="rose",
            secondary_hue="gray",
            neutral_hue="gray",
        ),
        css="""
            .gradio-container {
                max-width: 100% !important;
                padding: 1rem !important;
            }
            footer {
                display: none !important;
            }
        """
    )