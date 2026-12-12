# Shared settings for the reproduce/ scripts. Override any of these from the environment.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export STABLEWM_HOME=${STABLEWM_HOME:-$HOME/.stable-wm}   # datasets/, checkpoints/, emb_cache/
PY=${PY:-python}
ev() { $PY scripts/lewm_eval.py "$@" 2>&1 | grep --line-buffered -E "success=|Error|error:" ; }
