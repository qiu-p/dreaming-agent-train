set -e
cd /var/tmp/dream-smoke-1211; source paths.sh
python -m pip install --disable-pip-version-check --index-url https://mirrors.aliyun.com/pypi/simple --timeout 80 "pytest>=8,<10" "pytest-asyncio>=1" 
cd dreaming-agent-train
python -m pytest -q -p no:cacheprovider tests/test_training.py tests/test_data_catalog.py tests/test_data_dataset.py tests/test_upstream_training.py tests/test_trajectory.py
