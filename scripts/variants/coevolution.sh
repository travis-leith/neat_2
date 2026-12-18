# Variant set for scripts/sweep.sh: coevolution runs. Each variant changes one setting from the defaults
# (see configs/tic_tac_toe.toml).
# shellcheck disable=SC2034
declare -A VARIANTS=(
    [baseline]=""
    [win_speed_0]=$'[coevolution.points]\nwin_speed = 0.0'
    [win_speed_0.1]=$'[coevolution.points]\nwin_speed = 0.1'
    [win_speed_0.2]=$'[coevolution.points]\nwin_speed = 0.2'
    [win_speed_0.2_loss_0.3]=$'[coevolution.points]\nwin_speed = 0.2\nloss = 0.3'
    [threshold_min_0.1]=$'[neat]\nthreshold_min = 0.1'
)
