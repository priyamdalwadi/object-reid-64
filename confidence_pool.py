"""Fetch only the registered ABO groups. No model scoring."""
import family_pool

CATEGORIES=['TABLE','HOME_MIRROR','HEADBOARD','CABINET','BED','LIGHT_FIXTURE','WALL_ART','RUG']

if __name__=='__main__':
    family_pool.CATS=CATEGORIES
    family_pool.OUT=family_pool.ROOT/'confidence-new'
    family_pool.build(32,'confidence-manifest.csv',False)
