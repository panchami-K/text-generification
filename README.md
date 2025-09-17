Genre Detection
A lightweight genre and sound keyword prediction system that analyzes text scenes or stories and predicts possible genres (e.g., horror, mystery, romance, action) and sound effect (SFX) keywords.

This project uses:

Keyword-based matching

Semantic similarity with SentenceTransformers

Pretrained emotion/genre mapping with transformers

📂 Project Structure
text
genre_detection/
│── inference.py         # Core class GenrePredictor (genre + keyword detection logic)
│── prompt_builder.py    # (Extendable) prompt construction utilities
│── requirements.txt     # Dependencies
│── README.md            # Project documentation
⚡ Features
Sentence-level genre classification using:

Keyword dictionary lookups

Semantic similarity with embeddings

Sound keyword extraction (e.g., footsteps, thunder) for background SFX use

Parallelized prediction for large documents/stories

Extendable emotion-to-genre mapping strategy

🔧 Installation
Create a virtual environment and install dependencies:

bash
# Clone the repo
git clone https://github.com/panchami-K/text-generification.git
cd genre_detection

# (Optional) create virtual environment
python -m venv venv
source venv/bin/activate    # On Linux/Mac
venv\Scripts\activate       # On Windows

# Install requirements
pip install -r requirements.txt
📦 Requirements
Your requirements.txt should include:

text
torch
transformers
sentence-transformers
pyyaml
requests
(Adjust versions if needed.)

▶️ Usage
Example: Running Test Script
bash
python inference.py
Or run your custom test file (as given in your main section):

bash
python test_large_story.py
Example Code
python
from inference import GenrePredictor

predictor = GenrePredictor()

story_text = """
The abandoned mansion sat at the end of the street...
Suddenly, a blood-curdling scream echoed from the attic...
"""

results = predictor.predict_scene(story_text)

for res in results:
    print("Sentence:", res["sentence"])
    print("Genres detected:", res["detected_genres"])
    print("Sound keywords:", res["sound_keywords"])
    print("----")
📝 Sample Output
text
📄 Sentence-level Genre & Sound Keyword Prediction (Large Story)
================================================================================

Sentence 1: The abandoned mansion sat at the end of the street, its windows shattered...
  Genres detected: ['horror']
  Sound keywords: ['creaking']

Sentence 2: Shadows flickered in the candlelight, and a cold wind howled...
  Genres detected: ['horror']
  Sound keywords: ['cold wind']
...
🚀 Extending the Project
Add more genres and their keywords in GENRE_KEYWORDS (in inference.py).

Customize the Emotion-to-Genre mapping in EMOTION_TO_GENRE_MAP.

Add sound design mappings for background audio generation.

📜 License
MIT License. Free to use and modify.