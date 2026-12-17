from collections import Counter
import pytest
import numpy as np
from synapses.anatomy import assemble, identify, compare, LOBE


def test_only_unique_left_visual_kcs_with_known_transmitter():
    labels = {"a":dict(cell_type="KCg-d",side="left",top_nt="dopamine",known_nt="acetylcholine"),
              "b":dict(cell_type="KCg-d",side="right")}
    slots = identify(["a","b","","x"],labels)
    assert [s["exclude"] is None for s in slots]==[True,False,False,False]
    with pytest.raises(ValueError):
        identify(["a","a"],labels)


def test_dan_contact_requires_matching_compartment_and_lobe():
    labels = {k:dict(cell_type=t,side="right",known_nt="") for k,t in
              {"a":"KCg-d","b":"KCg-d","c":"CRE011","d":"PAM08","e":"PPL103",
               "f":"MBON05","g":"MBON12"}.items()}
    slots = [dict(root=k,index=i,exclude=None) for i,k in enumerate(["a","b"])]
    data = Counter({("a","f",LOBE,"ACH"):3,("a","g",LOBE,"ACH"):7,
            ("b","f","MB_ML_R","ACH"):5,("b","g",LOBE,"ACH"):2,
            ("d","a",LOBE,"DA"):1,("e","b",LOBE,"DA"):3,
            ("f","c","CRE_L","GLUT"):5,("g","c","CRE_L","ACH"):12})
    arrays,_ = assemble(slots,labels,"c",data)
    np.testing.assert_array_equal(arrays["kc_to_mbon"],[[3,0],[7,2]])
    np.testing.assert_array_equal(arrays["eligible"],[[True,False],[False,True]])
    np.testing.assert_array_equal(arrays["mbon_to_cre"],[5,12])


def test_filter_counts_contacts_across_regions_for_each_pair():
    a,b,c=("x","y","A","GLUT"),("x","y","B","GLUT"),("x","z","A","GLUT")
    all_edges = Counter({a:3,b:2,c:4})
    compare(all_edges,Counter({a:3,b:2}))
    with pytest.raises(ValueError):
        compare(all_edges,Counter({a:3,c:4}))
