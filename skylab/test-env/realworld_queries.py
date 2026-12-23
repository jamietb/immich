"""The searches the real-world libraries of seed_realworld.py are judged with, and their answers.

A search is a text a person would type and a rule that says, for one picture, whether it is
what was asked for:

  yes    it is: the thing is marked in the picture and takes at least `share` of it, or at
         least two of the picture's five sentences say so;
  maybe  it might be: the thing is marked but tiny, or one sentence says so. Such a picture
         is neither a right result nor a wrong one, and nothing has to find it;
  no     it is not.

Each search belongs to one of two halves, and so does each library:

  calibration  what the relevance settings were chosen on;
  validation   what they are checked on. Nothing was chosen by looking at these.

Pascal VOC (the account `val`) and the clean single-subject photographs of
seed_relevance.py (`riley`) are validation as a whole.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CALIBRATION, VALIDATION = "calibration", "validation"


@dataclass(frozen=True)
class Query:
    text: str
    half: str
    # Any of these marked in the picture ...
    labels: tuple[str, ...] = ()
    # ... and, if given, every one of these too (a dog *and* a frisbee).
    also: tuple[str, ...] = ()
    # Words in the sentences that describe the picture (a regular expression).
    words: str | None = None
    # With labels and words both given: True when a picture needs both, False when either will do.
    both: bool = False
    # The least share of the picture the marked thing must take to count as a yes.
    share: float = 0.02
    # The kind of search: "thing", "broad", "specific" or "nothing" (the library has none).
    kind: str = "thing"
    _pattern: re.Pattern | None = field(default=None, compare=False, repr=False)

    def judge(self, asset: dict) -> str:
        marked = asset["labels"]
        share = max((marked.get(label, 0.0) for label in self.labels), default=0.0)
        if self.also and not all(label in marked for label in self.also):
            share = 0.0
        said = 0
        if self.words:
            pattern = re.compile(self.words, re.I)
            said = sum(1 for sentence in asset.get("captions", ()) if pattern.search(sentence))
        by_label = "yes" if share >= self.share else ("maybe" if share > 0 else "no")
        by_words = "yes" if said >= 2 else ("maybe" if said == 1 else "no")
        if not self.labels:
            return by_words
        if not self.words:
            return by_label
        if self.both:
            if by_label == "yes" and by_words == "yes":
                return "yes"
            return "no" if "no" in (by_label, by_words) else "maybe"
        if "yes" in (by_label, by_words):
            return "yes"
        return "maybe" if "maybe" in (by_label, by_words) else "no"


C, V = CALIBRATION, VALIDATION

FOOD = ("banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake")
ANIMALS = ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")
VEHICLES = ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat")

# For libraries made of COCO photographs (morgan, nico, toni).
COCO_QUERIES = [
    # One thing, half of them for choosing the settings and half for checking them.
    Query("a dog", C, ("dog",)),
    Query("cat", C, ("cat",)),
    Query("a horse", C, ("horse",)),
    Query("an elephant", C, ("elephant",)),
    Query("a giraffe", C, ("giraffe",)),
    Query("a bird", C, ("bird",)),
    Query("a train", C, ("train",)),
    Query("a bus", C, ("bus",)),
    Query("an airplane", C, ("airplane",)),
    Query("a motorcycle", C, ("motorcycle",)),
    Query("a bicycle", C, ("bicycle",)),
    Query("a boat", C, ("boat",)),
    Query("pizza", C, ("pizza",)),
    Query("a cake", C, ("cake",)),
    Query("a laptop", C, ("laptop",)),
    Query("a clock", C, ("clock",), share=0.005),
    Query("a bed", C, ("bed",)),
    Query("a toilet", C, ("toilet",)),
    Query("an umbrella", C, ("umbrella",)),
    Query("a kite", C, ("kite",), share=0.003),
    Query("a skateboard", C, ("skateboard",), share=0.005),
    Query("a tennis racket", C, ("tennis racket",), share=0.005),
    Query("a traffic light", C, ("traffic light",), share=0.003),
    Query("a stop sign", C, ("stop sign",), share=0.005),
    Query("a teddy bear", C, ("teddy bear",)),
    Query("a zebra", V, ("zebra",)),
    Query("a cow", V, ("cow",)),
    Query("sheep", V, ("sheep",)),
    Query("a bear", V, ("bear",)),
    Query("a truck", V, ("truck",)),
    Query("a car", V, ("car",)),
    Query("a fire hydrant", V, ("fire hydrant",), share=0.005),
    Query("a bench", V, ("bench",)),
    Query("a sandwich", V, ("sandwich",)),
    Query("a banana", V, ("banana",), share=0.01),
    Query("broccoli", V, ("broccoli",), share=0.01),
    Query("a donut", V, ("donut",), share=0.01),
    Query("a hot dog", V, ("hot dog",), share=0.01),
    Query("a couch", V, ("couch",)),
    Query("a tv", V, ("tv",), share=0.01),
    Query("a refrigerator", V, ("refrigerator",)),
    Query("a sink", V, ("sink",), share=0.01),
    Query("a vase", V, ("vase",), share=0.005),
    Query("a surfboard", V, ("surfboard",), share=0.005),
    Query("a snowboard", V, ("snowboard",), share=0.005),
    Query("skis", V, ("skis",), share=0.003),
    Query("a frisbee", V, ("frisbee",), share=0.002),
    Query("a baseball bat", V, ("baseball bat",), share=0.002),
    Query("a cell phone", V, ("cell phone",), share=0.003),
    Query("a suitcase", V, ("suitcase",), share=0.01),
    Query("a book", V, ("book",), share=0.01),
    # Broad and abstract.
    Query("food", C, FOOD, words=r"\b(food|meal|dinner|lunch|breakfast|plate of)\b", kind="broad"),
    Query("animals", C, ANIMALS, kind="broad"),
    Query("people", C, ("person",), share=0.05, kind="broad"),
    Query("a kitchen", C, words=r"\bkitchen\b", kind="broad"),
    Query("the beach", C, words=r"\bbeach\b", kind="broad"),
    Query("snow", C, words=r"\b(snow|snowy|ski|skiing|skier|snowboard\w*)\b", kind="broad"),
    Query("a city street", C, words=r"\b(street|city|road|intersection)\b", kind="broad"),
    Query("vehicles", V, VEHICLES, kind="broad"),
    Query("sport", V, ("sports ball", "baseball bat", "baseball glove", "tennis racket", "skateboard", "surfboard", "skis", "snowboard", "frisbee"),
          words=r"\b(tennis|baseball|soccer|skateboard\w*|surf\w*|ski\w*|snowboard\w*|frisbee|game)\b", share=0.002, kind="broad"),  # fmt: skip
    Query("a bathroom", V, words=r"\b(bathroom|restroom|toilet)\b", kind="broad"),
    Query("a living room", V, words=r"\bliving room\b", kind="broad"),
    Query("children", V, words=r"\b(child|children|kid|kids|boy|girl|baby|toddler)\b", kind="broad"),
    Query("water", V, words=r"\b(water|ocean|lake|river|sea|wave|waves)\b", kind="broad"),
    Query("at night", V, words=r"\b(night|dark|evening|lit up)\b", kind="broad"),
    Query("a holiday", V, words=r"\b(beach|vacation|tourists?|luggage|suitcases?|airport|mountains?)\b", kind="broad"),
    # Specific: two things at once, or a thing doing something.
    Query("a man riding a horse", C, ("horse",), words=r"\b(riding|rides|rider|ride)\b", both=True, kind="specific"),
    Query("a dog catching a frisbee", C, ("dog",), also=("frisbee",), share=0.01, kind="specific"),
    Query("a woman holding an umbrella", C, ("umbrella",), words=r"\b(woman|women|lady|girl)\b", both=True, share=0.01, kind="specific"),
    Query("a birthday cake with candles", C, ("cake",), words=r"\b(birthday|candles?)\b", both=True, share=0.01, kind="specific"),
    Query("a red double-decker bus", C, ("bus",), words=r"\bdouble[- ]decker\b", both=True, kind="specific"),
    Query("a cat sleeping on a bed", V, ("cat",), also=("bed",), kind="specific"),
    Query("a person surfing a wave", V, ("surfboard",), words=r"\b(surf\w*|wave)\b", both=True, share=0.003, kind="specific"),
    Query("a tennis player hitting a ball", V, ("tennis racket",), words=r"\btennis\b", both=True, share=0.003, kind="specific"),
    Query("a black and white photo", V, words=r"\bblack and white\b", kind="specific"),
    Query("a plate of food on a table", V, FOOD, also=("dining table",), kind="specific"),
    Query("a wedding", V, words=r"\b(wedding|bride|groom)\b", kind="specific"),
    # Nothing of the kind in the library, as far as the sentences say (dump_distances.py
    # reports any that it has after all; those are then judged by their words).
    Query("a submarine", C, words=r"\bsubmarines?\b", kind="nothing"),
    Query("an astronaut in space", C, words=r"\b(astronauts?|outer space|space station)\b", kind="nothing"),
    Query("a chessboard", C, words=r"\b(chess|chessboard)\b", kind="nothing"),
    Query("a volcano erupting", C, words=r"\b(volcano|lava|erupt\w*)\b", kind="nothing"),
    Query("the Eiffel tower", C, words=r"\beiffel\b", kind="nothing"),
    Query("a dinosaur skeleton", V, words=r"\b(dinosaurs?|skeleton)\b", kind="nothing"),
    Query("a rollercoaster", V, words=r"\b(roller ?coasters?)\b", kind="nothing"),
    Query("an x-ray image", V, words=r"\bx-?rays?\b", kind="nothing"),
    Query("a spider web", V, words=r"\b(spider|cobweb|web)\b", kind="nothing"),
    Query("fireworks", V, words=r"\bfireworks?\b", kind="nothing"),
    Query("a camel in the desert", V, words=r"\b(camels?|desert)\b", kind="nothing"),
]

# For the pictures seed_realworld.py draws (nico).
MADE_QUERIES = [
    Query("a screenshot of a chat", V, ("chat",)),
    Query("a document", V, ("document",)),
    Query("a receipt", V, ("receipt",)),
    Query("text", V, ("screen or paper",), kind="broad"),
]

# For Pascal VOC (val): validation as a whole. Its boxes are generous, so a thing counts from
# 3 % of the picture.
VOC_QUERIES = [
    Query("an aeroplane", V, ("aeroplane",), share=0.03),
    Query("a bicycle", V, ("bicycle",), share=0.03),
    Query("a bird", V, ("bird",), share=0.03),
    Query("a boat", V, ("boat",), share=0.03),
    Query("a bottle", V, ("bottle",), share=0.03),
    Query("a bus", V, ("bus",), share=0.03),
    Query("a car", V, ("car",), share=0.03),
    Query("cat", V, ("cat",), share=0.03),
    Query("a chair", V, ("chair",), share=0.03),
    Query("a cow", V, ("cow",), share=0.03),
    Query("a dining table", V, ("diningtable",), share=0.03),
    Query("a dog", V, ("dog",), share=0.03),
    Query("a horse", V, ("horse",), share=0.03),
    Query("a motorbike", V, ("motorbike",), share=0.03),
    Query("people", V, ("person",), share=0.05, kind="broad"),
    Query("a potted plant", V, ("pottedplant",), share=0.03),
    Query("sheep", V, ("sheep",), share=0.03),
    Query("a sofa", V, ("sofa",), share=0.03),
    Query("a train", V, ("train",), share=0.03),
    Query("a television", V, ("tvmonitor",), share=0.03),
    Query("animals", V, ("bird", "cat", "cow", "dog", "horse", "sheep"), share=0.03, kind="broad"),
    Query("vehicles", V, ("aeroplane", "bicycle", "boat", "bus", "car", "motorbike", "train"), share=0.03, kind="broad"),
    Query("furniture", V, ("chair", "diningtable", "sofa"), share=0.03, kind="broad"),
    # Not among the twenty kinds; whether a picture shows one anyway is not known.
    Query("a submarine", V, kind="nothing"),
    Query("an astronaut in space", V, kind="nothing"),
    Query("a chessboard", V, kind="nothing"),
    Query("a volcano erupting", V, kind="nothing"),
    Query("an x-ray image", V, kind="nothing"),
    Query("fireworks", V, kind="nothing"),
]

# VOC's names for what COCO calls something else, for searches over both libraries at once.
COCO_AS_VOC = {
    "airplane": "aeroplane", "motorcycle": "motorbike", "couch": "sofa", "tv": "tvmonitor",
    "potted plant": "pottedplant", "dining table": "diningtable",
}  # fmt: skip
