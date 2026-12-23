#!/usr/bin/env bash
# Runs the experiments of the paper, one after the other.  From anywhere:
#     bash experiments/run_all.sh                 # everything (more than a day on one GPU)
#     bash experiments/run_all.sh B A             # only the listed experiments
# Experiments: B A F G D H E S1 S2 C I figures; see experiments/README.md.
# Finished parts are skipped when a run is started again, except in B.
# A F G D H E record times: run them alone, one at a time, on an idle machine.
set -eo pipefail
cd "$(dirname "$0")"
PY="python -I"
ALL="B A F G D H E S1 S2 C I figures"

run() {       # run <script> <folder> <name> <arguments>: writes <folder>/results/<name>.json and .log
  local script=$1 out=$2/results/$3; shift 3; mkdir -p "$(dirname $out)"
  $PY $script "${@/@/$out.json}" 2>&1 | tee -a $out.log
}
planar() {    # planar <seed>
  for c in rot3_30 tri_rings blob_square nested_star moons rings; do flow flow2d $c flow2d_$c $1; done
}
shapes() { for c in bunny_armadillo armadillo_bunny; do flow flow3d $c $c $1; done; }
colors() {
  if [ -f ../data/images/s3.bmp ] && [ -f ../data/images/t3.bmp ]; then flow flow3d color:s3.bmp:t3.bmp color_s3_t3 $1
  else echo "SKIPPED color_s3_t3: data/images/s3.bmp and t3.bmp are missing (see README.md)"; fi
  flow flow3d color:starry_night.jpg:ste_victoire.jpg color_starry_night_ste_victoire $1
}
flow() {      # flow <script> <case> <name> <seed>
  mkdir -p flow/results
  $PY flow/$1.py $2 flow/results/$3 10000 0.1 100 $4 2>&1 | tee -a flow/results/${3}_seed$4.log
}

for e in ${@:-$ALL}; do
  case $e in
    B) run simulation/num_projections.py simulation num_projections @ ;;
    A) for d in 10 50; do run simulation/tightness.py simulation tightness_d$d $d @; done ;;
    F) for d in 10 50; do run simulation/budget.py simulation budget_d$d $d @; done ;;
    D) planar 0 ;;
    G) shapes 0 ;;
    H) colors 0 ;;
    S1|S2) planar ${e#S}; shapes ${e#S}; colors ${e#S} ;;
    E) run timing/run_time.py timing time @ ;;
    C) for s in null shift; do for d in 2 10 50; do run sample_complexity/rates.py sample_complexity ${s}_d$d $s $d @; done; done ;;
    I) run otdd/run_otdd.py otdd mnist MNIST ../data/mnist @
       run otdd/run_otdd.py otdd cifar10_pca784 CIFAR10 ../data/cifar10 @ 12 784 ;;
    figures) mkdir -p output; python examples/examples_orth.py output/examples_orth
       python figures.py output; python tables.py output
       for c in bunny_armadillo armadillo_bunny; do
         if [ -f flow/results/$c.json ]; then python flow/render.py flow/results/$c output/shapes_$c; fi; done ;;
    *) echo "unknown experiment: $e"; exit 1 ;;
  esac
done
