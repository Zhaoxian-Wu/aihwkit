"""Save observer state for both ordinary return and propagated exceptions."""
def run_with_receipt(function,record):
    code=1
    try:
        result=function()
        code=int(result or 0)
        return code
    except SystemExit as exc:
        code=int(exc.code or 0)
        raise
    finally:
        record(code)
