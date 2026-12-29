import base64
import io

import numpy as np
from PIL import Image

from app.segmentation import segment, tree
from app.severity import estimate_severity


def test_tree_mask_respects_leaf_and_is_separate_from_severity():
    pixels = np.full((160, 160, 3), [40, 160, 40], dtype=np.uint8)
    pixels[50:90, 50:90] = [140, 78, 38]
    leaf = np.ones((160, 160), dtype=bool)
    leaf[:80] = False
    mask = segment(pixels, leaf, tree())
    assert not mask[:80].any()
    assert mask[80:90, 50:90].all()
    image = Image.fromarray(pixels)
    result = estimate_severity(image, "Tomato___Early_blight", False, "confident")
    assert result.experimental["baseline"] == result.affected_area_pct
    data = base64.b64decode(result.experimental["mask"].split(",")[1])
    assert Image.open(io.BytesIO(data)).size == (160, 160)
    assert estimate_severity(image, "Tomato___healthy", True, "confident").experimental is None
    assert estimate_severity(image, "", False, "not_recognised").experimental is None
