# When to use

Image-text pool filtering when you want to drop weakly aligned caption / alt-text pairs before CLIP-style training.

Fits when each row already has a caption-like string and a paired text string, and a cheap alignment score is enough for a smoke or prototype keep set. Typical inputs are web image-text pairs or caption dumps with noisy alt text.
