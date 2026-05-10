@"
# EE471 Project 3 - RoboMunch Artist Chatbot

RoboMunch is a simple artist chatbot application developed with Gradio. The application allows the user to chat with RoboMunch, receive digital art prompt ideas, use voice input through speech-to-text, and generate images from text prompts.

## Features

- Text-to-image generation using Tiny Stable Diffusion
- Artist chatbot responses using SmolLM2
- Voice input with Whisper speech-to-text
- Prompt input box for image generation
- Paint button for generating images
- Chat input and chat output boxes
- Custom RoboMunch-style Gradio interface

## Models Used

- Image Generation Model: segmind/tiny-sd
- Chatbot Model: HuggingFaceTB/SmolLM2-360M-Instruct
- Speech-to-Text Model: openai/whisper-tiny.en

## Project Structure

- app.py: Main application file
- assets/avatar.png: RoboMunch avatar image
- requirements.txt: Required Python libraries
- generated_images/: Folder for generated image outputs

## How to Run

First install the required libraries:

pip install -r requirements.txt

Then run the application:

python app.py

After running the file, Gradio will provide a local URL. Open that URL in your browser to use the RoboMunch application.

## Application Workflow

1. The user asks RoboMunch for a digital art prompt in the Chat Studio.
2. RoboMunch generates a short art prompt idea.
3. The user copies the prompt into the prompt input box.
4. The user presses the Paint button.
5. The generated image appears in the Image Output Box.
6. The user can also record voice input and convert it into text using the microphone button.

## Notes

This project was developed for EE471 Project 3. The main goal is to demonstrate a working artist chatbot interface with image generation, text chat, and speech-to-text functionality.
"@ | Set-Content README.md