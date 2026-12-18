#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${repo_dir}/third_party/InfiniTrain"
revision="$(tr -d '\r\n' < "${repo_dir}/third_party/InfiniTrain.version")"
if [[ ! "${revision}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Invalid pinned InfiniTrain revision" >&2
  exit 1
fi

verify_framework() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 (standard library only) is required to verify the pinned framework." >&2
    exit 1
  fi
  python3 "${repo_dir}/scripts/verify_pinned_infinitrain.py" "${source_dir}"
}

verify_bundled_dependency() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 (standard library only) is required to verify bundled dependency sources." >&2
    exit 1
  fi
  python3 "${repo_dir}/scripts/verify_bundled_dependency.py" "${source_dir}" "$@"
}

if [[ -L "${source_dir}" ]]; then
  echo "Refusing to change a framework directory symlink: ${source_dir}" >&2
  exit 1
fi
if [[ ! -e "${source_dir}/.git" ]]; then
  if [[ -f "${source_dir}/CMakeLists.txt" ]] &&
     [[ -f "${source_dir}/infini_train/include/core/privateuse1_backend.h" ]]; then
    verify_framework
    for component in eigen gflags glog googletest; do
      verify_bundled_dependency "${component}"
    done
    printf 'Using bundled framework/dependency sources (expected revision %s); no download needed.\n' "${revision}"
    exit 0
  fi
  if [[ -d "${source_dir}" ]] && [[ -n "$(ls -A -- "${source_dir}")" ]]; then
    echo "${source_dir} contains a source snapshot without Git metadata." >&2
    echo "Use a fresh checkout/archive with an empty third_party/InfiniTrain, or set INFINITRAIN_SOURCE_DIR explicitly." >&2
    exit 1
  fi
  git init "${source_dir}"
  git -C "${source_dir}" remote add origin https://github.com/InfiniTensor/InfiniTrain.git
fi
if [[ -n "$(git -C "${source_dir}" status --porcelain --untracked-files=normal --ignore-submodules=all)" ]]; then
  echo "Refusing to change a modified InfiniTrain checkout: ${source_dir}" >&2
  exit 1
fi
if ! git -C "${source_dir}" cat-file -e "${revision}^{commit}" 2>/dev/null; then
  git -C "${source_dir}" fetch --depth 1 origin "${revision}"
fi
git -C "${source_dir}" checkout --detach "${revision}"

git_dependencies=()
for component in eigen gflags glog googletest; do
  dependency="third_party/${component}"
  dependency_dir="${source_dir}/${dependency}"
  if [[ -L "${dependency_dir}" ]]; then
    echo "Refusing to change a dependency directory symlink: ${dependency_dir}" >&2
    exit 1
  elif [[ -e "${dependency_dir}/.git" ]]; then
    if [[ -n "$(git -C "${dependency_dir}" status --porcelain --untracked-files=normal)" ]]; then
      echo "Refusing to change a modified dependency checkout: ${dependency_dir}" >&2
      exit 1
    fi
    git_dependencies+=("${dependency}")
  elif [[ -d "${dependency_dir}" ]] && [[ -n "$(ls -A -- "${dependency_dir}")" ]]; then
    gitlink_commit="$(git -C "${source_dir}" rev-parse "HEAD:${dependency}")"
    verify_bundled_dependency "${component}" --gitlink-commit "${gitlink_commit}"
  else
    git_dependencies+=("${dependency}")
  fi
done
if (( ${#git_dependencies[@]} )); then
  git -C "${source_dir}" -c url.https://github.com/.insteadOf=git@github.com: \
    submodule update --init --recursive --depth 1 --jobs 4 -- "${git_dependencies[@]}"
  for dependency in "${git_dependencies[@]}"; do
    gitlink_commit="$(git -C "${source_dir}" rev-parse "HEAD:${dependency}")"
    verify_bundled_dependency "${dependency##*/}" --gitlink-commit "${gitlink_commit}"
  done
else
  echo "Using verified bundled dependency sources; no download needed."
fi
verify_framework
printf 'InfiniTrain pinned at %s\n' "${revision}"
