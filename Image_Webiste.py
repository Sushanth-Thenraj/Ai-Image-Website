import streamlit as st
import re
from google import generativeai as genai
from google.generativeai import types
from PIL import Image
from io import BytesIO
import base64
import mimetypes
from config import GEMINI_API_KEY

# Initialize the generative AI client. The library exposes a configure function
# for setting the API key; we alias `client` to `genai` so existing calls like
# `client.models.generate_content_stream(...)` keep working.
genai.configure(api_key=GEMINI_API_KEY)
client = genai


def _find_stream_func(client_obj):
    """Try to find a streaming/generation function on the client object.

    Returns a callable or None. We try a few attribute paths commonly used by
    different library versions.
    """
    # candidate attribute sequences (prefix, name)
    candidates = [
        ("models", "generate_content_stream"),
        ("", "generate_content_stream"),
        ("", "generate_stream"),
        ("", "generate"),
        ("", "responses_stream"),
        ("", "responses"),
    ]

    for prefix, name in candidates:
        try:
            target = getattr(client_obj, prefix) if prefix else client_obj
            func = getattr(target, name, None)
            if callable(func):
                return func
        except Exception:
            continue
    return None

def is_prompt_safe(prompt: str) -> bool:
    forbidden_keywords = ["violence", "hate", "weapon", "drugs", "porn", "kill", "abuse", "murder", "terrorism"]
    pattern = re.compile("|".join(forbidden_keywords), re.IGNORECASE)
    return not bool(pattern.search(prompt))

def generate_image(prompt: str):
    if not is_prompt_safe(prompt):
        return None, "The prompt contains inappropriate content. Please try again with a different prompt."
    try:
        model= "gemini-2.0-flash-preview-image-generation"
        # Build the request payload. Some versions of the SDK expose helper
        # classes under `google.generativeai.types`, but others don't. Try to
        # create typed objects first and fall back to plain dicts if the
        # attributes aren't available.
        try:
            contents = [
                types.Content(
                    role="user",
                    parts=[
                        types.TextContentPart(
                            text=prompt
                        )
                    ]
                )
            ]
        except Exception:
            # Fallback plain payload shape — the client accepts JSON-like dicts
            contents = [
                {
                    "role": "user",
                    "parts": [
                        {"type": "text", "text": prompt}
                    ]
                }
            ]

        try:
            generate_content_config = types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
                response_mime_type="text/plain",
            )
        except Exception:
            generate_content_config = {
                "response_modalities": ["IMAGE", "TEXT"],
                "response_mime_type": "text/plain",
            }
        # Prefer the higher-level GenerativeModel API when available (newer SDKs).
        iterator = None
        try:
            GM = getattr(client, "GenerativeModel", None)
            if GM is not None:
                # Instantiate the model wrapper and request streaming content
                try:
                    model_obj = GM(model)
                    iterator = model_obj.generate_content(
                        contents,
                        generation_config=generate_content_config,
                        stream=True,
                    )
                except TypeError:
                    # Some overloads may expect keyword names or different param shapes
                    try:
                        iterator = model_obj.generate_content(
                            contents, generation_config=generate_content_config, stream=True
                        )
                    except Exception:
                        iterator = None
        except Exception:
            iterator = None

        # If GenerativeModel wasn't available or didn't return a stream, fall back
        # to searching for other generation/stream functions on the client.
        if iterator is None:
            stream_func = _find_stream_func(client)
            if stream_func is None:
                return None, (
                    "No compatible generation/stream function found on the configured generative AI client. "
                    "Please check the installed SDK version."
                )

            # Try calling the stream function with keyword args first; if that fails
            # due to signature mismatch, try passing a single request dict.
            try:
                iterator = stream_func(
                    model=model,
                    contents=contents,
                    generate_content_config=generate_content_config,
                )
            except TypeError:
                try:
                    request = {"model": model, "contents": contents, "generate_content_config": generate_content_config}
                    iterator = stream_func(request)
                except Exception as e:
                    return None, f"Failed to call generation function: {e}"
            except Exception as e:
                return None, f"Failed to call generation function: {e}"

            # If the function returned a single response object instead of an iterator,
            # wrap it so we can handle it uniformly.
            if not hasattr(iterator, "__iter__"):
                iterator = [iterator]

        for chunk in iterator:
            # Skip if no candidates
            candidates = getattr(chunk, "candidates", None)
            if not candidates:
                # Might be a text-only chunk; skip
                continue

            candidate = candidates[0]
            content = getattr(candidate, "content", None)
            if not content:
                continue

            # Try to find inline/base64 image data in the first part
            parts = getattr(content, "parts", None) or []
            if parts:
                part0 = parts[0]
                inline_data = getattr(part0, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    data_b64 = inline_data.data
                    # If it's a bytes-like object, accept it directly; otherwise assume base64 string
                    try:
                        if isinstance(data_b64, (bytes, bytearray)):
                            image_bytes = bytes(data_b64)
                        else:
                            image_bytes = base64.b64decode(data_b64)
                        image = Image.open(BytesIO(image_bytes))
                        return image, None
                    except Exception:
                        # If decoding/opening fails, continue to next chunk
                        continue

            # Some responses may include an `image` field with base64 data
            image_field = getattr(content, "image", None)
            if image_field and getattr(image_field, "data", None):
                try:
                    image_bytes = base64.b64decode(image_field.data)
                    image = Image.open(BytesIO(image_bytes))
                    return image, None
                except Exception:
                    continue

            # If chunk contains plain text, skip it
            if getattr(chunk, "text", None):
                continue

        return None, "No image was generated."
    except Exception as e:
        return None, f"An error occurred while generating the image: {str(e)}"
    
def main():
    st.set_page_config(page_title="AI Image Generator", page_icon="🖼️", layout= "centered")
    st.title("🖼️ AI Image Generator")
    st.write("Generate images using Google's Gemini AI model." \
    "Example prompts: 'A futuristic cityscape at sunset', 'A serene mountain lake with reflections', 'A vibrant coral reef teeming with marine life'")
    st.info("This application uses Google's Gemini AI model to generate images based on your prompts. Please ensure your prompts are appropriate and do not contain any offensive or harmful content.")

    with st.form(key="image_gen_form"):
        prompt = st.text_area(
            label="Enter your image prompt:",
            height=150,
            placeholder="Describe the image you want to generate..."
        )
        submit_button = st.form_submit_button(label="Generate Image")

    if submit_button:
        if not prompt.strip():
            st.error("Please enter a valid prompt.")
            return
        else:
            with st.spinner("Generating image..."):
                image, error_message = generate_image(prompt)
            if error_message:
                st.error(error_message)
            elif image:
                st.image(image, caption="Generated Image", use_column_width=True)
                st.session_state.generated_image = image
            else:
                st.error("Failed to generate image. Please try again.")
    # If an image was previously generated and stored in session state, show a download button
    if hasattr(st.session_state, "generated_image") and st.session_state.generated_image:
        img_buffer = BytesIO()
        st.session_state.generated_image.save(img_buffer, format="PNG")
        byte_im = img_buffer.getvalue()

        st.download_button(
            label="Download Image",
            data=byte_im,
            file_name="generated_image.png",
            mime="image/png",
        )

if __name__ == "__main__":
    main()            