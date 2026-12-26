
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def generate_scan_summary(predicted_class, probabilities):
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-6.1-terra")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing from .env")

    client = OpenAI(api_key=api_key)

    scores = "\n".join(
        f"{name}: {score * 100:.2f}%"
        for name, score in probabilities.items()
    )

    prompt = f"""
You are an educational medical information assistant.

A research prototype has analyzed a brain MRI image.

Predicted category: {predicted_class}

Model output scores:
{scores}

Write a patient-friendly educational summary with these sections:

1. AI-assisted result
2. What this predicted category generally means
3. General treatment approaches doctors may consider
4. Recommended next steps
5. Important limitations

Safety requirements:
- This is not a confirmed diagnosis.
- Do not prescribe medicines or personalized treatment.
- Treatment depends on specialist assessment and further investigations.
- Recommend review by a qualified radiologist and treating doctor.
- Model scores are not medical probabilities.
- Do not invent MRI findings, tumor grade, stage, size or location.
- Use simple, clear language.
"""

    response = client.responses.create(
        model=model,
        input=prompt
    )

    return response.output_text
