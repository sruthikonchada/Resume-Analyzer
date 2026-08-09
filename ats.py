from flask import Flask, request, jsonify, render_template
from google import genai
from pypdf import PdfReader
import json
import os

app = Flask(__name__)

# Replace with your actual API key
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

@app.route('/')
def index():
    return render_template('Ats.html')

@app.route("/analyze", methods=["POST"])
def analyze_resume():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # Job Description is optional now (but recommended for match score)
    job_description = request.form.get('job_description', "")

    try:
        resume_text = extract_text_from_pdf(file)

        # Enhanced Prompt for Dual Analysis
        prompt = f"""
        You are an expert Career Coach and ATS (Applicant Tracking System). 
        Analyze the RESUME TEXT provided below. 
        
        If a JOB DESCRIPTION (JD) is provided, compare the resume against it.
        If no JD is provided, just analyze the resume quality generally.

        Return a strict JSON object with this structure:
        {{
            "resume_quality_score": <integer 0-100 (General quality of writing/formatting)>,
            "recommended_roles": [
                "Role 1", "Role 2", "Role 3"
            ],
            "general_improvements": [
                "Fix 1 (max 8 words)", "Fix 2 (max 8 words)"
            ],
            "jd_match": {{
                "match_score": <integer 0-100 (Relevance to JD, set to 0 if no JD)>,
                "verdict": "<String: 'High Match', 'Moderate Match', 'Low Match' or 'No JD Provided'>",
                "missing_keywords": [
                    "Keyword 1", "Keyword 2"
                ]
            }}
        }}

        JOB DESCRIPTION:
        {job_description}

        RESUME TEXT:
        {resume_text}
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        return jsonify(json.loads(response.text))

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=8080, debug=True)