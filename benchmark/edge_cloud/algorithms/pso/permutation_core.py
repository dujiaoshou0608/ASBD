"""Permutation PSO matching the supplied edge_cloud main.py search update order.
The evaluator is injected: matching the search does NOT establish legacy fitness reproduction.
"""
import numpy as np

class PermutationPSO:
    def __init__(self,particles=50,iterations=300):
        self.particles=int(particles);self.iterations=int(iterations)
        if self.particles<1 or self.iterations<1:raise ValueError('positive search budget required')
    def search(self,n,evaluate,rng):
        if n<1:raise ValueError('nonempty permutation required')
        pos=[rng.permutation(n) for _ in range(self.particles)]
        velocity=[np.zeros_like(x) for x in pos]
        personal=[x.copy() for x in pos];values=np.full(self.particles,np.inf)
        cache={};calls=0
        def score(x):
            nonlocal calls
            key=tuple(map(int,x))
            if key not in cache:
                v=float(evaluate(x))
                if not np.isfinite(v):raise ValueError('nonfinite PSO score')
                cache[key]=v;calls+=1
            return cache[key]
        global_pos=pos[0].copy();global_value=score(global_pos)
        for _ in range(self.iterations):
            for j in range(self.particles):
                # Two scalar random draws per particle, as in the supplied source.
                velocity[j]=(.5*velocity[j]+rng.rand()*(personal[j]-pos[j])+rng.rand()*(global_pos-pos[j]))
                pos[j]=np.argsort(np.argsort(pos[j]+velocity[j]))
                value=score(pos[j])
                if value<values[j]:values[j]=value;personal[j]=pos[j].copy()
                if value<global_value:global_value=value;global_pos=pos[j].copy()
        return global_pos,global_value,dict(particles=self.particles,iterations=self.iterations,
            score_requests=1+self.particles*self.iterations,unique_scores=calls)
