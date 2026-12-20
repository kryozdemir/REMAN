import numpy as np

HUMAN_HEIGHT = 1.8
Z_MIN = 0.5
Z_MAX = 3.5


def effective_radius(z, human_r, robot_r):

    z = float(z)

    assert Z_MIN <= z <= Z_MAX

    R = human_r + robot_r

    gap = max(
        human_r-z,
        z-(HUMAN_HEIGHT-human_r),
        0.0
    )

    radius = np.sqrt(
        max(0.0, R*R-gap*gap)
    )

    return float(radius), float(gap)


def project_people(
    robot_xy, people, z,
    human_r, robot_r
):

    robot_xy = np.asarray(
        robot_xy,dtype=float
    )

    R = human_r + robot_r

    radius,gap = effective_radius(
        z,human_r,robot_r
    )

    projected = {}

    for pid,p in people.items():

        p = np.asarray(p,dtype=float)





        if gap > R:
            continue

        displacement = p-robot_xy

        rho = np.linalg.norm(displacement)




        if rho < 1e-9:

            projected[pid] = p.copy()

        else:

            shift = R-radius

            projected[pid] = (
                p + shift*displacement/rho
            )

    return projected


def geometry_tests():

    rh,rr = 0.35,0.40

    R = rh+rr

    robot = np.zeros(2)

    people = {
        0:np.array([1.5,0.0]),
        1:np.array([0.0,2.0]),
        2:np.array([0.0,0.0])
    }

    p = project_people(
        robot,people,1.2,rh,rr
    )

    assert p.keys()==people.keys()

    for i in p:
        assert np.array_equal(p[i],people[i])




    cases = 0

    for z in np.linspace(.5,3.5,61):

        re,gap = effective_radius(z,rh,rr)

        for rho in np.linspace(.01,3,150):

            physical_clearance = (
                np.hypot(rho,gap)-R
            )

            q = project_people(
                robot,
                {0:np.array([rho,0.0])},
                z,rh,rr
            )

            if 0 not in q:

                assert physical_clearance > 0

            else:

                virtual_clearance = (
                    np.linalg.norm(q[0])-R
                )

                if abs(physical_clearance)>1e-8:

                    assert (
                        physical_clearance<0
                    ) == (
                        virtual_clearance<0
                    )

            cases += 1




    values = [
        effective_radius(z,rh,rr)[0]
        for z in np.linspace(1.45,3.5,100)
    ]

    assert np.all(np.diff(values)<=1e-10)

    print("GEOMETRY CASES:",cases)
    print("GEOMETRY TESTS: PASS")


if __name__=="__main__":
    geometry_tests()
