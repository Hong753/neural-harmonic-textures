# Sourced by the Bash prior scripts, which run with nounset enabled.
# Conda and its compiler hooks read optional variables during environment switches.
set +u
source "$("${CONDA_EXE:-conda}" info --base)/etc/profile.d/conda.sh"
set -u

nht_conda_activate() {
    local -  # Restore caller's shell options on return, keeping environment exports.
    set +u
    conda activate "$1"
}
