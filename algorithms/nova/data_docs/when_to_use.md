# When to use

Instruction-data filtering when you already have instruction / response pairs and want to drop rows the target model finds unfamiliar or low quality before SFT.

Fits when you can sample several answers per instruction and compare them with the gold output. Typical inputs are Alpaca-style SFT dumps that mix easy, familiar items with odd or hallucinated rows.
