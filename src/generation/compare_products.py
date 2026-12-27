
from pathlib import Path

import torch
from PIL import Image

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor
)
from qwen_vl_utils import process_vision_info


MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


class ProductVisualComparator:

    def __init__(self):

        print("Loading Qwen processor...")

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)

        print("Loading Qwen2-VL-2B-Instruct in FP16...")

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True
        )

        self.model.eval()

        print("Qwen model ready!")

    def load_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")

        # Reduce image size to control CPU memory usage.
        image.thumbnail((448, 448), Image.Resampling.LANCZOS)

        return image

    def compare(
        self,
        query_image_path,
        retrieved_products,
        question=None
    ):

        if len(retrieved_products) != 5:
            raise ValueError(
                "Expected exactly 5 retrieved products."
            )

        query_image = self.load_image(query_image_path)

        content = [
            {
                "type": "text",
                "text": "QUERY PRODUCT IMAGE:"
            },
            {
                "type": "image",
                "image": query_image
            }
        ]

        for index, product in enumerate(retrieved_products, start=1):

            product_image = self.load_image(
                product["image_path"]
            )

            title = product.get("title", "Title unavailable")
            product_id = product.get("product_id", "Unknown")

            content.append({
                "type": "text",
                "text": (
                    f"RETRIEVED PRODUCT {index}: "
                    f"Product ID: {product_id}. "
                    f"Title: {title}."
                )
            })

            content.append({
                "type": "image",
                "image": product_image
            })

        if question is None:
            question = (
                "Compare the query product with the five retrieved "
                "products."
            )

        instruction = f"""
You are a visual product comparison assistant.

{question}

Analyze the query product against the five retrieved products.

Return the answer using these sections:

1. QUERY PRODUCT DESCRIPTION
Describe its visible category, colours, patterns, shape,
design and other observable characteristics.

2. PRODUCT-BY-PRODUCT COMPARISON
For each retrieved product, explain:
- Visual similarities with the query.
- Visible differences.
- Whether it is strongly, moderately or weakly visually similar.
- The visual evidence supporting your assessment.

3. COMPARISON TABLE
Include columns:
Product, Similarities, Differences, Visual similarity.

4. OVERALL CONCLUSION
Identify which retrieved products look most similar and explain why.

IMPORTANT RULES:
- Base visual observations on the images.
- Product titles are contextual information, not visual evidence.
- Do not assume material, dimensions, quality or brand authenticity.
- If an attribute cannot be verified visually, say "Not visually
  determinable".
- Do not invent product specifications.
- Distinguish visible evidence from assumptions.
- Keep the answer concise and specific.
"""

        content.append({
            "type": "text",
            "text": instruction
        })

        messages = [
            {
                "role": "user",
                "content": content
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )

        inputs = inputs.to("cpu")

        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs[
                "pixel_values"
            ].to(torch.float16)

        print("Starting six-image product comparison...")

        with torch.inference_mode():

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False
            )

        input_length = inputs["input_ids"].shape[1]

        generated_ids_trimmed = [
            output_ids[input_length:]
            for output_ids in generated_ids
        ]

        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        result = response[0]

        output_dir = Path("outputs/predictions")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "product_comparison.txt"
        output_file.write_text(result, encoding="utf-8")

        print("\n========== PRODUCT COMPARISON ==========\n")
        print(result)

        print(f"\nSaved result to: {output_file}")

        return result
