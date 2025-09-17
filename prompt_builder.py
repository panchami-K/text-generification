from inference import GenrePredictor

def test_large_story_prediction():
    predictor = GenrePredictor()
    
    story_text = """
    The abandoned mansion sat at the end of the street, its windows shattered and floors creaking under the weight of decay.
    Shadows flickered in the candlelight, and a cold wind howled through the corridors. 
    Suddenly, a blood-curdling scream echoed from the attic, sending shivers down the spine.
    Thunder roared in the distance and rain lashed against the windows as the detective tiptoed through the dark hallway, searching for clues.
    A mysterious note lay on the dusty floor, hinting at secrets long hidden and a puzzle waiting to be solved.
    Meanwhile, a brave knight prepared his sword for a magical quest to slay the dragon that terrorized the kingdom.
    The wizard's spellbook glowed under the moonlight, casting mystical lights across the enchanted forest.
    In a distant galaxy, a spaceship soared past alien planets, lasers firing and robots assisting in the mission to save humanity.
    The young couple embraced tenderly under the cherry blossom trees, sharing a passionate kiss as the sunset painted the sky.
    Laughter echoed from the carnival as the comedian told hilarious jokes, making everyone cheer and clap.
    Footsteps pounded on the wooden floor as the action hero chased the villain through narrow streets, explosions rattling nearby buildings.
    A cowboy rode across the prairie, his hat tilted and revolver at the ready, as the western showdown approached the dusty town.
    The historian meticulously examined ancient scrolls in the grand library, uncovering secrets of lost civilizations and medieval empires.
    Waves crashed against the ship’s hull as the adventurer braved the storm, navigating treacherous waters in search of hidden treasure.
    The haunted forest whispered eerie secrets, and a zombie staggered from the mist, its groans echoing through the night.
    """

    results = predictor.predict_scene(story_text)
    
    print("\n📄 Sentence-level Genre & Sound Keyword Prediction (Large Story)")
    print("="*80)
    for idx, res in enumerate(results, 1):
        print(f"\nSentence {idx}: {res['sentence']}")
        print(f"  Genres detected: {res['detected_genres']}")
        print(f"  Sound keywords: {res['sound_keywords']}")

if __name__ == "__main__":
    test_large_story_prediction()
