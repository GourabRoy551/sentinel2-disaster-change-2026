from shapely.geometry import box
from src.chips import weak_candidate_cells

def test_large_grid_is_sampled_without_enumerating_population():
    # This bounding grid has 10^12 cells; materializing it cannot be practical.
    extent=box(0,0,2560*10**6,2560*10**6)
    first=weak_candidate_cells(extent,480)
    second=weak_candidate_cells(extent,480)
    keys=lambda cells:[(row,col) for _,row,col,_ in cells]
    assert len(first)==480 and len(set(keys(first)))==480
    assert keys(first)==keys(second)
    assert all(extent.covers(cell) for _,_,_,cell in first)

def test_filtering_preserves_complete_eligible_grid_with_holes():
    extent=box(0,0,2560*5,2560*4).difference(box(2560,2560,2560*3,2560*3))
    expected=set()
    for col in range(5):
        for row in range(4):
            cell=box(col*2560,row*2560,(col+1)*2560,(row+1)*2560)
            if cell.intersection(extent).area/cell.area>=.6:expected.add((row,col))
    cells=weak_candidate_cells(extent,100)
    assert {(row,col) for _,row,col,_ in cells}==expected
    assert len(cells)==len(expected)
