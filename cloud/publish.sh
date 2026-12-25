#!/bin/bash
# Pushes the folder `out` as a single commit to results/<name>/<system>.
set -e
mkdir -p out; cd out
[ -f exit.txt ] || echo 1 > exit.txt
find . -type f -size +90M -delete
echo "$GITHUB_SHA" > sha.txt
git init -q -b r
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A && git commit -q -m "Results of $GITHUB_SHA"
git push -q -f "https://x-access-token:$TOKEN@github.com/$GITHUB_REPOSITORY.git" "r:refs/heads/results/${GITHUB_REF_NAME#cloud/}/$1"
