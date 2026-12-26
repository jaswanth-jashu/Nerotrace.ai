
def generate_scan_summary(predicted_class, probabilities):
    """
    Generate an educational summary locally.
    Does not require an external API or internet connection.
    """

    educational_information = {
        "glioma": {
            "name": "Glioma",
            "description": (
                "Glioma is a broad category of tumors that arise "
                "from glial cells in the brain or spinal cord. "
                "The model's prediction alone cannot confirm its presence."
            ),
            "treatment": (
                "Depending on the confirmed tumor type, grade, location "
                "and patient's condition, specialists may consider "
                "surgery, radiation therapy, chemotherapy, targeted "
                "therapy or other appropriate approaches."
            )
        },

        "meningioma": {
            "name": "Meningioma",
            "description": (
                "Meningioma is a tumor that develops from the membranes "
                "surrounding the brain and spinal cord. Many are slow-growing, "
                "but clinical assessment is necessary."
            ),
            "treatment": (
                "Depending on its characteristics and symptoms, doctors "
                "may recommend observation with regular imaging, surgery "
                "or radiation therapy."
            )
        },

        "pituitary": {
            "name": "Pituitary-region tumor",
            "description": (
                "This model category represents images labelled pituitary "
                "in the training dataset. It does not establish the exact "
                "tumor type or confirm a pituitary diagnosis."
            ),
            "treatment": (
                "Treatment depends on the confirmed diagnosis and hormone "
                "function. Specialists may consider monitoring, medication, "
                "surgery or radiation therapy when appropriate."
            )
        },

        "notumor": {
            "name": "No-tumor dataset category",
            "description": (
                "The model classified this image into its no-tumor "
                "training category. This does not establish that the "
                "brain is medically normal or exclude other abnormalities."
            ),
            "treatment": (
                "No treatment recommendation can be made from this "
                "classification alone. A qualified radiologist should "
                "review the complete MRI and clinical information."
            )
        }
    }

    predicted_class = predicted_class.lower().strip()

    if predicted_class not in educational_information:
        return "Unable to generate an educational summary for this category."

    info = educational_information[predicted_class]

    sorted_scores = sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True
    )

    score_lines = "\n".join(
        f"- {name.title()}: {score * 100:.2f}% model score"
        for name, score in sorted_scores
    )

    summary = f"""
NEUROTRACE AI – SCAN REVIEW SUMMARY

1. AI-ASSISTED RESULT
Predicted category: {info['name']}

The AI model assigned this image to the {info['name']} category.
This is an experimental image-classification result, not a diagnosis.

2. MODEL OUTPUT SCORES
{score_lines}

These scores represent the model's outputs, not the probability
that a patient has a particular disease.

3. UNDERSTANDING THE PREDICTED CATEGORY
{info['description']}

4. GENERAL TREATMENT INFORMATION
{info['treatment']}

5. RECOMMENDED NEXT STEPS
- Obtain review by a qualified radiologist.
- Consider the complete MRI examination and clinical history.
- Discuss confirmed findings with the treating specialist.
- Do not make treatment decisions based on this AI output.

IMPORTANT MEDICAL NOTICE
NeuroTrace AI is an experimental research prototype.
It is not clinically validated and cannot diagnose disease,
determine tumor grade or stage, or prescribe treatment.
The AI output must not replace professional medical advice.
"""

    return summary.strip()
