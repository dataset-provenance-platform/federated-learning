"""Generated Amharic news-like sentences, for tests and for installing without a network."""

import random

TOPICS = {
    "business": "ገበያ ባንክ ንግድ ብር ኢኮኖሚ ነጋዴ ዋጋ ኩባንያ",
    "health": "ሆስፒታል ሐኪም ክትባት በሽታ ጤና መድኃኒት ታካሚ ነርስ",
    "politics": "ምርጫ ፓርላማ መንግሥት ፓርቲ ሚኒስትር ሕግ ምክርቤት ፖለቲካ",
    "sports": "እግርኳስ ጨዋታ ቡድን ጎል ሊግ ተጫዋች አሰልጣኝ ሩጫ",
}
COMMON = ["በአዲስ", "አበባ", "ዛሬ", "ተገለጸ", "ነው", "እና", "ላይ", "የሚገኝ", "ከተማ", "ሪፖርት", "ሰዎች", "አዲስ", "ዓመት"]


def make_rows(count: int, seed: int) -> list[tuple[str, str]]:
    """Sentences with two words of their topic between common words."""
    chooser, names, made = random.Random(seed), sorted(TOPICS), []
    for number in range(count):
        label = names[number % len(names)]
        words = chooser.sample(TOPICS[label].split(), 2) + chooser.sample(COMMON, 6)
        chooser.shuffle(words)
        made.append((f"{' '.join(words)} {number}", label))
    return made
