"""Load config.env from the repo root if it exists (optional, env vars can also be set directly)."""

import os

def load_env_if_exists():
    """Load config.env file if it exists and python-dotenv is available."""
    try:
        from dotenv import load_dotenv
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config.env')
        if os.path.exists(env_path):
            load_dotenv(env_path)
            return True
    except ImportError:
        # no python-dotenv, skip
        pass
    return False

