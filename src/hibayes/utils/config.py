from difflib import get_close_matches
from typing import Any, Dict, Set


def validate_config_keys(
    config: Dict[str, Any], allowed_keys: Set[str], config_name: str
) -> None:
    """Validate that config only contains allowed keys, with suggestions for typos."""
    unknown_keys = set(config.keys()) - allowed_keys
    if unknown_keys:
        suggestions = []
        for key in sorted(unknown_keys, key=str):
            matches = get_close_matches(str(key), allowed_keys, n=1, cutoff=0.6)
            if matches:
                suggestions.append(f"'{key}' (did you mean '{matches[0]}'?)")
            else:
                suggestions.append(f"'{key}'")

        raise ValueError(
            f"Unknown keys in {config_name}: {', '.join(suggestions)}. "
            f"Allowed keys are: {sorted(allowed_keys)}"
        )


def ensure_config_mapping(section: Any, config_name: str) -> Dict[str, Any]:
    """Return a config section as a dict, treating an empty section as {}.

    Raises if the section is set to something other than a mapping, so a
    misplaced list or string fails loudly instead of being read as defaults.
    """
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(
            f"Expected {config_name} to be a mapping of keys to values, "
            f"got {type(section).__name__}: {section!r}"
        )
    return section
