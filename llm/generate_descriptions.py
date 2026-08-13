"""
llm/generate_descriptions.py
─────────────────────────────
Generates discriminative visual descriptions for zero-shot class names using
a Large Language Model (Google Gemini) with a rich pre-cached fallback.

Design
──────
For each class name the LLM is prompted to produce N visually discriminative
sentences that highlight fine-grained appearance cues (colour, shape, texture,
size, habitat). These descriptions replace hand-crafted attribute annotation and
form the textual prototypes used by the LLM-CLIP model.

Caching strategy
────────────────
All generated descriptions are cached to a JSON file so repeated runs do not
re-query the API. Only missing classes trigger new API calls.

Fallback chain
──────────────
  1. Cache file (llm/cached_descriptions.json) — always checked first
  2. Live Gemini API call — if key is available
  3. Template-based fallback — "A photo of a {class_name}" × N
"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert computer vision researcher who specialises in describing "
    "visual appearance of animals, objects, and scenes for zero-shot image "
    "classification. Your descriptions must be visually discriminative — they "
    "should help distinguish this class from visually similar classes."
)

USER_PROMPT_TEMPLATE = """Generate {n} distinct, visually discriminative sentences
that describe the appearance of "{class_name}" for use in image classification.

Requirements:
- Each sentence must focus on VISUAL properties: colour, texture, shape, size,
  body markings, appendages, habitat appearance, distinguishing features.
- Sentences must be specific enough to differentiate this class from similar ones.
- Do NOT use non-visual facts (e.g. diet, behaviour, geographic origin).
- Keep each sentence concise (15–30 words).
- Return ONLY a JSON array of strings, no explanation.

Example output format:
["Sentence 1.", "Sentence 2.", "Sentence 3."]
"""


# ─────────────────────────────────────────────────────────────────────────────
# DescriptionGenerator
# ─────────────────────────────────────────────────────────────────────────────

class DescriptionGenerator:
    """
    Generates and caches discriminative visual descriptions for class names.

    Parameters
    ----------
    config : dict
        The 'llm' section of config.yaml.
    n_descriptions : int
        Number of descriptions to generate per class.
    """

    def __init__(self, config: dict, n_descriptions: int = 7):
        self.config = config
        self.n = n_descriptions
        self.cache_path = Path(config.get("cache_file", "llm/cached_descriptions.json"))
        self.fallback = config.get("fallback_to_cache", True)
        self.force    = config.get("force_regenerate", False)
        self.provider = config.get("provider", "cached_only")

        # Load existing cache
        self._cache: Dict[str, List[str]] = {}
        self._load_cache()

        # Initialise LLM client (lazy)
        self._client = None

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _load_cache(self):
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
            logger.info(f"Loaded {len(self._cache)} cached class descriptions.")

    def _save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, indent=2, ensure_ascii=False)

    # ── LLM client ────────────────────────────────────────────────────────────

    def _get_client(self):
        if self._client is not None:
            return self._client

        api_key = self.config.get("api_key") or os.environ.get(
            self.config.get("api_key_env", "GEMINI_API_KEY"), ""
        )

        if not api_key:
            logger.warning("No Gemini API key found. Using cache / fallback only.")
            return None

        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model_name = self.config.get("model_name", "gemini-1.5-flash")
            self._client = genai.GenerativeModel(
                model_name,
                system_instruction=SYSTEM_PROMPT,
            )
            logger.info(f"Gemini client initialised ({model_name}).")
        except Exception as e:
            logger.warning(f"Could not initialise Gemini client: {e}")
            self._client = None

        return self._client

    # ── Core generation ───────────────────────────────────────────────────────

    def _call_llm(self, class_name: str) -> Optional[List[str]]:
        client = self._get_client()
        if client is None:
            return None

        prompt = USER_PROMPT_TEMPLATE.format(class_name=class_name, n=self.n)

        for attempt in range(3):
            try:
                response = client.generate_content(prompt)
                text = response.text.strip()

                # Extract JSON array from response
                match = re.search(r'\[.*?\]', text, re.DOTALL)
                if match:
                    descriptions = json.loads(match.group())
                    if isinstance(descriptions, list) and len(descriptions) > 0:
                        return [str(d) for d in descriptions[:self.n]]

                logger.warning(f"Unexpected LLM response format for '{class_name}': {text[:200]}")
                return None

            except Exception as e:
                wait = 2 ** attempt
                logger.warning(f"LLM call failed (attempt {attempt+1}): {e}. Retrying in {wait}s…")
                time.sleep(wait)

        return None

    def _fallback_description(self, class_name: str) -> List[str]:
        """Minimal template-based fallback when no API or cache is available."""
        name = class_name.replace("+", " ").replace("_", " ")
        return [
            f"A photo of a {name}.",
            f"An image showing a {name} with its characteristic visual features.",
            f"The {name} is recognisable by its distinctive appearance and markings.",
            f"A clear view of a {name} displaying typical colouration and body shape.",
            f"The {name} can be identified by its unique physical characteristics.",
        ][:self.n]

    # ── Public API ────────────────────────────────────────────────────────────

    def get_descriptions(self, class_name: str) -> List[str]:
        """
        Return a list of discriminative descriptions for *class_name*.

        Lookup order: cache → LLM → fallback.
        """
        key = class_name.lower().strip()

        # Cache hit (unless force-regenerate)
        if not self.force and key in self._cache:
            return self._cache[key]

        # Try LLM
        if self.provider != "cached_only" and not class_name.startswith("class_"):
            descriptions = self._call_llm(class_name)
            if descriptions:
                self._cache[key] = descriptions
                self._save_cache()
                logger.info(f"Generated {len(descriptions)} descriptions for '{class_name}'")
                return descriptions

        # Fallback to builtin cache
        if self.fallback and key in self._cache:
            logger.debug(f"Using cached descriptions for '{class_name}'")
            return self._cache[key]

        # Last resort: template fallback
        logger.warning(f"Using template fallback for '{class_name}'")
        desc = self._fallback_description(class_name)
        self._cache[key] = desc
        return desc

    def get_all_descriptions(self, class_names: List[str]) -> Dict[str, List[str]]:
        """
        Return descriptions for all class names.

        Parameters
        ----------
        class_names : List[str]
            List of class names (e.g., from GBUDataset.class_names).

        Returns
        -------
        dict mapping class_name → List[str]
        """
        result = {}
        missing = []

        for name in class_names:
            key = name.lower().strip()
            if not self.force and key in self._cache:
                result[name] = self._cache[key]
            else:
                missing.append(name)

        if missing:
            logger.info(f"Generating descriptions for {len(missing)} classes via LLM…")
            for i, name in enumerate(missing):
                logger.info(f"  [{i+1}/{len(missing)}] {name}")
                result[name] = self.get_descriptions(name)
                # Rate-limit: ~1 request / second
                if self.provider != "cached_only" and i < len(missing) - 1:
                    time.sleep(0.5)

        # Final save
        self._save_cache()
        return result

    def cache_stats(self) -> dict:
        return {
            "cached_classes": len(self._cache),
            "cache_file": str(self.cache_path),
        }
