# Genre Detection & Sound Keyword Predictor

A Python package for extracting **genres** and **sound effect (SFX) keywords** from text at the sentence level.  
Combines keyword matching, semantic similarity, and pretrained transformers to classify story/narrative content into genres like horror, mystery, romance, and more.

---

## Features

- Sentence-level genre prediction with keyword-based and semantic embedding methods  
- Sound effect keyword extraction to identify atmosphere and background cues  
- Parallelized processing of large stories and scenes for performance  
- Easy customization with extensible genre and emotion mappings  

---

## Project Structure

genre_detection/
│── inference.py # Core GenrePredictor class implementing detection logic
│── prompt_builder.py # Additional prompt utilities (optional extension)
│── requirements.txt # Python dependencies
│── README.md # This documentation



---

## Installation

Recommended: use a Python virtual environment

git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

Create and activate venv (optional)
python -m venv venv

Windows
venv\Scripts\activate

Linux/macOS
source venv/bin/activate

pip install -r requirements.txt



---

## Usage

Here is a minimal example to get started:

from inference import GenrePredictor

predictor = GenrePredictor()

text = """
The haunted mansion sat in silence as footsteps echoed from the shadows.
A mysterious note hinted at secrets waiting to be revealed.
"""

results = predictor.predict_scene(text)

for res in results:
print(f"Sentence: {res['sentence']}")
print(f"Genres detected: {res['detected_genres']}")
print(f"Sound keywords: {res['sound_keywords']}")
print("---")

text

---

## Sample Output

Sentence: The haunted mansion sat in silence as footsteps echoed from the shadows.
Genres detected: ['horror']
Sound keywords: ['footsteps']

Sentence: A mysterious note hinted at secrets waiting to be revealed.
Genres detected: ['mystery']
Sound keywords: []



---

## Extending the Project

- Add new genres and keywords in `GENRE_KEYWORDS` in `inference.py`  
- Expand or fine-tune emotion-to-genre mappings  
- Customize embedding models or thresholds for semantic matching  
- Integrate with real-time audio or text pipelines  

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

Your Name — your.email@example.com  
Project Link: https://github.com/your-username/your-repo-name

---

*Happy genre detecting!* 🎭
