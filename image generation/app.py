import torch
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler
import gradio as gr
from PIL import Image

# Model ID for DreamShaper v8
model_id = "Lykon/DreamShaper"

# Check for GPU
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model {model_id} on {device}...")

# Load pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None # Faster loading for Colab
)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.to(device)

def generate_fantasy_image(prompt, negative_prompt, steps, cfg_scale, width, height, seed):
    # Enhanced fantasy prompt engineering
    fantasy_prompt = f"fantasy world, magical, highly detailed, digital art, masterpiece, {prompt}"
    
    # Random seed handle
    generator = torch.Generator(device=device).manual_seed(int(seed)) if seed > 0 else None
    
    image = pipe(
        prompt=fantasy_prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=int(steps),
        guidance_scale=cfg_scale,
        width=int(width),
        height=int(height),
        generator=generator
    ).images[0]
    
    return image

# Custom CSS for Fantasy Theme
custom_css = """
body { background-color: #0f0c29; color: #e0e0e0; font-family: 'Inter', sans-serif; }
.gradio-container { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); border-radius: 20px; padding: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.5); }
#title { text-align: center; color: #ffd700; text-shadow: 0 0 10px #ffaa00; font-size: 2.5em; margin-bottom: 20px; }
.gr-button-primary { background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%) !important; border: none !important; }
.gr-input, .gr-slider { background-color: rgba(255,255,255,0.05) !important; color: white !important; border: 1px solid rgba(255,255,255,0.1) !important; }
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ✨ Fantasy World Image Generator ✨", elem_id="title")
    gr.Markdown("Create breathtaking enchanted landscapes, mythical creatures, and magical artifacts.")
    
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Enter your fantasy vision", placeholder="e.g., A floating castle in a violet nebula", lines=3)
            negative_prompt = gr.Textbox(label="Negative Prompt (Exclude these)", value="ugly, blurry, low quality, distorted, watermark", placeholder="Items to avoid")
            
            with gr.Accordion("Advanced Settings", open=False):
                with gr.Row():
                    steps = gr.Slider(minimum=10, maximum=50, step=1, value=30, label="Inference Steps")
                    cfg_scale = gr.Slider(minimum=1, maximum=20, step=0.5, value=7.5, label="Guidance Scale")
                with gr.Row():
                    width = gr.Slider(minimum=256, maximum=768, step=64, value=512, label="Width")
                    height = gr.Slider(minimum=256, maximum=768, step=64, value=512, label="Height")
                seed = gr.Number(label="Seed (-1 for random)", value=-1)
            
            generate_btn = gr.Button("Cast Spell (Generate)", variant="primary")
            
        with gr.Column():
            output_image = gr.Image(label="Generated Fantasy Image", type="pil", interactive=False)

    generate_btn.click(
        fn=generate_fantasy_image,
        inputs=[prompt, negative_prompt, steps, cfg_scale, width, height, seed],
        outputs=output_image
    )
    
    gr.Examples(
        examples=[
            ["A bioluminescent forest with glowing crystals and a spiritual deer", "ugly, blurry", 30, 8.0, 512, 512, -1],
            ["Steampunk dragon flying over a Victorian city made of gold", "low quality", 35, 7.5, 512, 512, -1],
            ["A wizard's tower perched on a cliff edge under a blood moon", "distorted", 30, 9.0, 512, 512, -1]
        ],
        inputs=[prompt, negative_prompt, steps, cfg_scale, width, height, seed]
    )

if __name__ == "__main__":
    demo.launch(share=True, show_error=True)
