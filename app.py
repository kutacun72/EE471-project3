# ============================================================
# 1. LIBRARIES AND IMPORTS
# ============================================================

import gradio as gr
import os
import base64
import random
from datetime import datetime

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# ============================================================
# 2. OUTPUT FOLDER AND ASSET PATHS
# ============================================================

OUTPUT_DIR = "generated_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

AVATAR_PATH = "assets/avatar.png"


# ============================================================
# 3. MODEL IDS
# ============================================================

IMAGE_MODEL_ID = "segmind/tiny-sd"
CHAT_MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
ASR_MODEL_ID = "openai/whisper-tiny.en"


# ============================================================
# 4. GLOBAL MODEL OBJECTS
# ============================================================

image_pipe = None
chat_tokenizer = None
chat_model = None
asr_pipe = None


# ============================================================
# 5. AVATAR IMAGE CONVERSION
# ============================================================

def image_to_base64(path):
    if not os.path.exists(path):
        return ""

    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


avatar_src = image_to_base64(AVATAR_PATH)


# ============================================================
# 6. CONTENT TO TEXT HELPER FUNCTION
# ============================================================

def content_to_text(content):
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, dict):
        if "text" in content:
            return content_to_text(content["text"])
        if "content" in content:
            return content_to_text(content["content"])
        return str(content)

    if isinstance(content, list):
        return " ".join(content_to_text(item) for item in content)

    if isinstance(content, tuple):
        return " ".join(content_to_text(item) for item in content)

    return str(content)


# ============================================================
# 7. LOAD TINY STABLE DIFFUSION
# ============================================================

def get_image_pipeline():
    global image_pipe

    if image_pipe is None:
        print("Loading Tiny Stable Diffusion model...")

        image_pipe = StableDiffusionPipeline.from_pretrained(
            IMAGE_MODEL_ID,
            torch_dtype=torch.float32,
            safety_checker=None,
            requires_safety_checker=False
        )

        if torch.cuda.is_available():
            image_pipe = image_pipe.to("cuda")
        else:
            image_pipe = image_pipe.to("cpu")

        image_pipe.enable_attention_slicing()
        image_pipe.enable_vae_slicing()

        print("Tiny Stable Diffusion loaded.")

    return image_pipe


# ============================================================
# 8. LOAD SMOLLM2 CHATBOT MODEL
# ============================================================

def get_chat_model():
    global chat_tokenizer, chat_model

    if chat_tokenizer is None or chat_model is None:
        print("Loading SmolLM2 chatbot model on CPU...")

        chat_tokenizer = AutoTokenizer.from_pretrained(CHAT_MODEL_ID)

        chat_model = AutoModelForCausalLM.from_pretrained(
            CHAT_MODEL_ID,
            torch_dtype=torch.float32
        )

        chat_model = chat_model.to("cpu")
        chat_model.eval()

        print("SmolLM2 loaded on CPU.")

    return chat_tokenizer, chat_model


# ============================================================
# 9. LOAD WHISPER SPEECH RECOGNITION MODEL
# ============================================================

def get_asr_pipeline():
    global asr_pipe

    if asr_pipe is None:
        print("Loading Whisper speech recognition model on CPU...")

        asr_pipe = pipeline(
            task="automatic-speech-recognition",
            model=ASR_MODEL_ID,
            device=-1
        )

        print("Whisper ASR loaded on CPU.")

    return asr_pipe


# ============================================================
# 10. IMAGE GENERATION FUNCTION
# ============================================================

def generate_image(prompt):
    prompt = content_to_text(prompt).strip()

    if not prompt:
        return None, "ERROR: Prompt box is empty."

    try:
        pipe = get_image_pipeline()

        image = pipe(
            prompt,
            num_inference_steps=30,
            guidance_scale=8.0,
            height=384,
            width=384
        ).images[0]

        filename = f"robomunch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        image_path = os.path.join(OUTPUT_DIR, filename)

        image.save(image_path)

        return image_path, "Image generated successfully."

    except Exception as e:
        print("Image generation failed:", e)
        return None, "ERROR: Image generation failed. Check terminal log."


# ============================================================
# 11. ART PROMPT REQUEST DETECTION
# ============================================================

def is_prompt_request(text):
    text = text.lower()

    keywords = [
        "prompt",
        "draw",
        "paint",
        "image",
        "art",
        "artwork",
        "generate",
        "create",
        "digital",
        "illustration",
        "picture",
        "scene",
        "design",
        "random",
        "another",
        "different",
        "new",
        "more"
    ]

    return any(keyword in text for keyword in keywords)


# ============================================================
# 12. NEW OR DIFFERENT PROMPT DETECTION
# ============================================================

def is_new_prompt_request(text):
    text = text.lower()

    keywords = [
        "another",
        "different",
        "new",
        "more",
        "again"
    ]

    return any(keyword in text for keyword in keywords)


# ============================================================
# 13. READ PREVIOUS BOT REPLIES
# ============================================================

def get_previous_bot_replies(history, limit=5):
    if not history:
        return []

    replies = []

    for item in reversed(history):
        if isinstance(item, dict):
            if item.get("role") == "assistant":
                text = content_to_text(item.get("content", "")).strip()
                if text and "Please ask RoboMunch" not in text:
                    replies.append(text)

        elif isinstance(item, tuple) and len(item) >= 2:
            text = content_to_text(item[1]).strip()
            if text and "Please ask RoboMunch" not in text:
                replies.append(text)

        if len(replies) >= limit:
            break

    return replies


# ============================================================
# 14. CREATIVE SEED FOR VARIETY
# ============================================================

def get_creative_seed(previous_replies):
    seed_options = [
        "ancient castle",
        "cyberpunk city",
        "deep ocean",
        "magical forest",
        "space station",
        "desert temple",
        "winter village",
        "floating island",
        "robot painter",
        "stormy lighthouse",
        "crystal cave",
        "futuristic train station"
    ]

    previous_text = " ".join(previous_replies).lower()

    unused_options = [
        seed for seed in seed_options
        if seed not in previous_text
    ]

    if unused_options:
        return random.choice(unused_options)

    return random.choice(seed_options)


# ============================================================
# 15. CLEAN SMOLLM2 REPLY
# ============================================================

def clean_chat_reply(reply):
    reply = content_to_text(reply).strip()

    labels_to_remove = [
        "<|assistant|>",
        "<|user|>",
        "Assistant:",
        "RoboMunch:",
        "MUNCH:",
        "Prompt:",
        "Image prompt:",
        "Digital art prompt:",
        "Try this prompt:",
        "Subject:",
        "OUTPUT:",
        "Output:"
    ]

    for label in labels_to_remove:
        reply = reply.replace(label, "")

    reply = reply.strip().strip("\"' ")

    lines = [line.strip() for line in reply.split("\n") if line.strip()]
    if lines:
        reply = lines[0]

    if ":" in reply:
        before_colon, after_colon = reply.split(":", 1)

        intro_markers = [
            "prompt",
            "here",
            "here's",
            "inspired",
            "suggest",
            "sure",
            "digital art",
            "art prompt"
        ]

        if after_colon.strip() and any(marker in before_colon.lower() for marker in intro_markers):
            reply = after_colon.strip()

    if len(reply.split()) > 45:
        reply = " ".join(reply.split()[:45]).strip(" ,.")

    return reply.strip()


# ============================================================
# 16. GENERATE TEXT WITH SMOLLM2
# ============================================================

def smol_generate(messages, max_new_tokens=80, temperature=0.65):
    tokenizer, model = get_chat_model()

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.12,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    reply = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return clean_chat_reply(reply)


# ============================================================
# 17. MAIN ROBO MUNCH PROMPT GENERATOR
# ============================================================

def generate_art_prompt_with_smol(user_message, history):
    try:
        previous_replies = get_previous_bot_replies(history, limit=5)
        wants_new_prompt = is_new_prompt_request(user_message)

        creative_seed = get_creative_seed(previous_replies)

        if wants_new_prompt and previous_replies:
            previous_text = " | ".join(previous_replies)

            request_text = (
                "Give one new digital art prompt. "
                "It must be different from these previous ideas: "
                + previous_text
                + ". Use a different subject and setting. "
                + "Optional inspiration: "
                + creative_seed
                + "."
            )

            temperature = 0.85

        else:
            request_text = (
                "Give one short digital art prompt for this request: "
                + user_message
                + ". Optional inspiration: "
                + creative_seed
                + "."
            )

            temperature = 0.65

        messages = [
            {
                "role": "system",
                "content": (
                    "You are RoboMunch, an artist chatbot. "
                    "Your job is to give one short prompt idea for image generation. "
                    "The answer should be useful for a text-to-image model. "
                    "Do not ask follow-up questions. "
                    "Keep the answer short."
                )
            },
            {
                "role": "user",
                "content": request_text
            }
        ]

        reply = smol_generate(
            messages,
            max_new_tokens=80,
            temperature=temperature
        )

        if not reply:
            return "Chat model returned an empty response. Please try again."

        return reply

    except Exception as e:
        print("Chat generation failed:", e)
        return "Chat model failed. Check terminal log."


# ============================================================
# 18. MAIN CHAT BEHAVIOR
# ============================================================

def robomunch_chat(user_message, history):
    if history is None:
        history = []

    user_message = content_to_text(user_message).strip()

    if not user_message:
        return history, ""

    lower_message = user_message.lower()

    if "hello" in lower_message or lower_message in ["hi", "hey"]:
        bot_reply = "Hello! Ask me for a digital art prompt."

    elif is_prompt_request(user_message):
        bot_reply = generate_art_prompt_with_smol(user_message, history)

    else:
        bot_reply = "Please ask RoboMunch for a digital art prompt."

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": bot_reply})

    return history, ""


# ============================================================
# 19. SPEECH RECOGNITION FUNCTION
# ============================================================

def transcribe_audio(audio_data):
    if audio_data is None:
        return "Please record a voice message first."

    try:
        asr = get_asr_pipeline()

        sample_rate, audio_array = audio_data
        audio_array = np.asarray(audio_array)

        if audio_array.ndim > 1:
            audio_array = np.mean(audio_array, axis=1)

        if audio_array.dtype != np.float32:
            if np.issubdtype(audio_array.dtype, np.integer):
                max_value = np.iinfo(audio_array.dtype).max
                audio_array = audio_array.astype(np.float32) / max_value
            else:
                audio_array = audio_array.astype(np.float32)

        result = asr({
            "array": audio_array,
            "sampling_rate": sample_rate
        })

        if isinstance(result, dict):
            text = result.get("text", "").strip()
        else:
            text = str(result).strip()

        if not text:
            return "Generate me a digital art prompt."

        return text

    except Exception as e:
        print("Speech recognition failed:", e)
        return "Speech recognition failed. Check terminal log."


# ============================================================
# 20. CUSTOM CSS STYLING
# ============================================================

custom_css = """
body, .gradio-container {
    background: #181818 !important;
}

footer {
    display: none !important;
}

#main-card {
    max-width: 450px !important;
    width: 450px !important;
    margin: 18px auto !important;
    padding: 24px !important;
    border-radius: 24px !important;
    background: linear-gradient(180deg, #151010 0%, #2f1d18 28%, #754b3b 62%, #f3bd91 100%) !important;
    box-shadow: 0 18px 45px rgba(0,0,0,0.60) !important;
    font-family: Georgia, serif !important;
}

#header-area {
    text-align: center;
    margin-bottom: 22px;
}

#brand-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
}

#brand-robo {
    color: #f7f1e9;
    font-size: 34px;
    font-family: Georgia, serif;
    letter-spacing: 1px;
}

#brand-munch {
    color: #d9992e;
    font-size: 22px;
    font-family: Georgia, serif;
    font-weight: bold;
}

#avatar-img {
    width: 60px;
    height: 60px;
    border-radius: 50%;
    border: 2px solid #c07335;
    object-fit: cover;
    box-shadow: 0 0 12px rgba(0,0,0,0.45);
}

.section-title {
    text-align: center;
    color: #f0e1d2;
    font-size: 22px;
    font-family: Georgia, serif;
    font-weight: bold;
    margin: 16px 0 12px 0;
}

#art-box, #chat-box {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid #9a4b24 !important;
    background: #250700 !important;
    box-shadow: 0 5px 16px rgba(0,0,0,0.45) !important;
}

#art-box img {
    object-fit: contain !important;
}

#image-status {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    margin-top: 6px !important;
}

#image-status textarea,
#image-status input {
    background: transparent !important;
    color: #f2c18c !important;
    border: none !important;
    font-size: 12px !important;
    text-align: center !important;
    box-shadow: none !important;
    min-height: 24px !important;
    height: 24px !important;
}

#prompt-row, #bottom-row {
    align-items: center !important;
    gap: 12px !important;
    margin-top: 12px !important;
}

#prompt-box,
#chat-input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#prompt-box > div,
#chat-input > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#prompt-box textarea,
#prompt-box input,
#chat-input textarea,
#chat-input input {
    background: linear-gradient(180deg, #3d1108 0%, #1b0301 100%) !important;
    color: #f4d2bc !important;
    border: 1px solid #8c4a24 !important;
    border-radius: 26px !important;
    font-style: italic !important;
    font-size: 13px !important;
    min-height: 48px !important;
    height: 48px !important;
    padding: 13px 16px !important;
    box-shadow: 0 5px 14px rgba(0,0,0,0.35) !important;
}

#prompt-box textarea::placeholder,
#prompt-box input::placeholder,
#chat-input textarea::placeholder,
#chat-input input::placeholder {
    color: #b98770 !important;
}

#paint-btn button,
#voice-btn button,
#send-btn button,
#paint-btn,
#voice-btn,
#send-btn {
    min-width: 52px !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 50% !important;
    background: linear-gradient(180deg, #381006 0%, #180301 100%) !important;
    color: #f2a23d !important;
    border: 1px solid #8c4a24 !important;
    font-size: 18px !important;
    box-shadow: 0 5px 14px rgba(0,0,0,0.35) !important;
}

#audio-recorder {
    min-height: 125px !important;
    border-radius: 16px !important;
    overflow: visible !important;
    border: 1px solid #7a3d21 !important;
    background: rgba(35, 7, 0, 0.45) !important;
    box-shadow: 0 5px 14px rgba(0,0,0,0.25) !important;
    margin-top: 10px !important;
    padding: 8px !important;
}

#audio-recorder label {
    display: none !important;
}

#audio-recorder button {
    background: #3d1108 !important;
    color: #f2c18c !important;
    border: 1px solid #8c4a24 !important;
    border-radius: 10px !important;
}

#audio-recorder select {
    background: #3d1108 !important;
    color: #f2c18c !important;
    border: 1px solid #8c4a24 !important;
    border-radius: 10px !important;
}

#audio-recorder .wrap,
#audio-recorder .container,
#audio-recorder .block {
    background: transparent !important;
    border: none !important;
}

.form, .block {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}

label span {
    color: #f3d9c1 !important;
    font-family: Arial, sans-serif !important;
    font-size: 11px !important;
}

#small-note {
    text-align: center;
    color: #3d1b12;
    font-size: 11px;
    font-family: Arial, sans-serif;
    margin-top: 12px;
    line-height: 1.25;
}
"""


# ============================================================
# 21. GRADIO UI, EVENTS, AND APP LAUNCH
# ============================================================

with gr.Blocks(title="RoboMunch") as demo:
    with gr.Column(elem_id="main-card"):

        gr.HTML(f"""
        <div id="header-area">
            <div id="brand-row">
                <span id="brand-robo">ROBO</span>
                <span id="brand-munch">MUNCH</span>
                <img id="avatar-img" src="{avatar_src}" onerror="this.style.display='none'">
            </div>
        </div>
        """)

        gr.HTML('<div class="section-title">Art Studio</div>')

        image_output = gr.Image(
            label="Image Output Box",
            show_label=False,
            height=250,
            elem_id="art-box"
        )

        image_status = gr.Textbox(
            value="",
            show_label=False,
            interactive=False,
            elem_id="image-status"
        )

        with gr.Row(elem_id="prompt-row"):
            prompt_input = gr.Textbox(
                placeholder="Type your prompt here.",
                show_label=False,
                elem_id="prompt-box",
                lines=1,
                max_lines=1,
                scale=7
            )

            paint_button = gr.Button(
                "🎨",
                elem_id="paint-btn",
                scale=1
            )

        gr.HTML('<div class="section-title">Chat Studio</div>')

        chatbot = gr.Chatbot(
            label="Chat Output Box",
            show_label=False,
            height=190,
            elem_id="chat-box"
        )

        audio_input = gr.Audio(
            sources=["microphone"],
            type="numpy",
            label="Voice Input Recorder",
            show_label=False,
            elem_id="audio-recorder"
        )

        with gr.Row(elem_id="bottom-row"):
            voice_button = gr.Button(
                "🎙",
                elem_id="voice-btn",
                scale=1
            )

            chat_input = gr.Textbox(
                placeholder="Type your message here.",
                show_label=False,
                elem_id="chat-input",
                lines=1,
                max_lines=1,
                scale=8
            )

            send_button = gr.Button(
                "➤",
                elem_id="send-btn",
                scale=1
            )

        gr.HTML(
            '<div id="small-note">Record voice, press 🎙 to transcribe, ask for a prompt, then paint it.</div>'
        )

        paint_button.click(
            fn=generate_image,
            inputs=prompt_input,
            outputs=[image_output, image_status]
        )

        send_button.click(
            fn=robomunch_chat,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
        )

        chat_input.submit(
            fn=robomunch_chat,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
        )

        voice_button.click(
            fn=transcribe_audio,
            inputs=audio_input,
            outputs=chat_input
        )


if __name__ == "__main__":
    demo.launch(css=custom_css)
