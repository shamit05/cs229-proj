import ray

def f(x):
    return x*x


print(f(2))



remote_f = ray.remote(f)

ray.get([remote_f.remote(i) for i in range(10)])