"""Metrics are computed ONLY from the common environment event/state history."""
resource_n=4

def get_objective(result,*args,**kwargs):
    if args or not isinstance(result,dict) or 'metrics' not in result:
        raise TypeError('Old edge/cloud-list evaluation is retired. Pass Environment.run(policy) result.')
    return result['metrics'].copy()
