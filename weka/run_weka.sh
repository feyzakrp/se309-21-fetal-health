#!/usr/bin/env bash
# Run J48 and RandomForest in Weka on data/ctg.arff (written by Section 6.6 of the notebook).
# 5-fold stratified cross-validation with seed 42; the saved model is trained on all data.
# Run from the repository root. Set WEKA_JAR to your weka.jar, e.g.
#   WEKA_JAR="/c/Program Files/Weka-3-9-6/weka.jar" bash weka/run_weka.sh
set -e
WEKA_JAR="${WEKA_JAR:-weka.jar}"
JAVA_OPTS="--add-opens java.base/java.lang=ALL-UNNAMED -Duser.language=en -Duser.country=US"

java $JAVA_OPTS -cp "$WEKA_JAR" weka.classifiers.trees.J48 \
    -t data/ctg.arff -x 5 -s 42 -d weka/j48.model > weka/j48.txt

java $JAVA_OPTS -cp "$WEKA_JAR" weka.classifiers.trees.RandomForest \
    -t data/ctg.arff -x 5 -s 42 -d weka/random_forest.model > weka/random_forest.txt

echo "Done: weka/j48.txt, weka/random_forest.txt, weka/*.model"
