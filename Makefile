.PHONY: test test-integration

test:
	python -m pytest -q

# Cross-platform: set RUN_INTEGRATION and clear addopts so -m integration is not filtered out.
test-integration:
	python -c "import os,subprocess,sys;e=dict(os.environ);e.update({'RUN_INTEGRATION':'1'});sys.exit(subprocess.run([sys.executable,'-m','pytest','-q','-m','integration','-o','addopts='],env=e).returncode)"
