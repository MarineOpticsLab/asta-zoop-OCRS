import xarray as xr
import numpy as np
import pandas as pd
from skimage import color


def RGBcalc(data_geo):
    nRrs443 = data_geo.Rrs_443/0.0095;
    nRrs488 = data_geo.Rrs_488/0.0071;
    nRrs555 = data_geo.Rrs_555/0.0077;

    highblue = (nRrs443 - np.min(nRrs443)) / \
            (np.max(nRrs443) - np.min(nRrs443))
    highgreen = (nRrs488 - np.min(nRrs488)) / \
            (np.max(nRrs488) - np.min(nRrs488))
    highred = (nRrs555 - np.min(nRrs555)) / \
            (np.max(nRrs555) - np.min(nRrs555))

    blue = nRrs443.where(nRrs443 < 1,other=highblue)
    green = nRrs488.where(nRrs488 < 1,highgreen)
    red = nRrs555.where(nRrs555 <1 ,highred)

    BLUE = blue.where(nRrs443 > 0,0)
    GREEN = green.where(nRrs488>0,0)
    RED = red.where(nRrs555>0,0)

    BLUE=BLUE**0.8;

    RGB = xr.concat([RED, GREEN, BLUE],dim='rgb')
    
    return RGB

def LUTimport(filepathstr):
    lut = pd.read_csv(filepathstr)
    lut_rgb = lut[['R','G','B']]
    lut_lab = color.rgb2lab(lut_rgb)
    lut_osm = lut.drop(columns = ['R','G','B'])

    return lut_lab, lut_osm

def deltaEcalcs(lut,image):
    ''' image = m x n x 3, lut = p x 3'''

    #convert to Lab colorspace
    im_lab = color.rgb2lab(image.where(image.sum(dim='rgb') != 0))
    
    #remove nans to make deltaE calc faster
    nonanarray = ~np.isnan(im_lab).any(axis=2)
    im_lab_nonans = im_lab[nonanarray]

    #deltaE cal, finding minimum deltaE, and its index
    deltaE = color.deltaE_ciede2000(lut.reshape(-1,1,3),im_lab_nonans.reshape(1,-1,3))
    deltaE_min = np.min(deltaE,axis=0)
    deltaE_min_idx = np.argmin(deltaE,axis=0)

    #putting nans back in
    deltaE_min_array = np.ones(nonanarray.shape)*np.nan
    deltaE_min_array[nonanarray] = deltaE_min
    deltaE_min_idx_array = np.ones(nonanarray.shape)*np.nan
    deltaE_min_idx_array[nonanarray] = deltaE_min_idx

    return deltaE_min_array, deltaE_min_idx_array

def deltaEcombine(lut1,lut2,image):
    '''lut1 = case 2 lut (N x 3),
    lut2 = case 2 + cal lut (M x 3),
    image = satellite image (P X Q X 3)'''
    c2min,c2idx = deltaEcalcs(lut1,image)
    calmin,calidx = deltaEcalcs(lut2,image)

    deltaE = np.where(c2min <= 4, c2min, calmin)
    deltaE_idx = np.where(c2min <= 4, c2idx, calidx)
    deltaE_lut = np.where(c2min <= 4, 0,1)

    return deltaE, deltaE_idx, deltaE_lut

def osmselect(lut1,lut2,deltaE,deltaEidx,deltaElut):
    '''lut1 = case 2 lut (N x 3),
    lut2 = case 2 + cal lut (M x 3)'''
    
    #convert to numpy arrays to deal with the nans
    lut1_vals = lut1.to_numpy()
    lut2_vals = lut2.to_numpy()
    
    m,n = deltaE.shape
    k = 4 #number of osms in cal lut
    
    #create masks
    valid = ~np.isnan(deltaE)
    mask_c2 = valid & (deltaElut == 0)
    mask_cal = valid & (deltaElut == 1)

    #make indices integers
    dEint = np.zeros_like(deltaEidx, dtype = int)
    dEint[valid] = deltaEidx[valid].astype(int)
    
    #make final OSM arrays (noting that CAL is the last OSM)
    osm_array = np.full((m,n,k), np.nan)
    osm_array[mask_c2,0:3] = lut1_vals[dEint[mask_c2]]
    osm_array[mask_c2,-1] = np.zeros(mask_c2.sum())
    osm_array[mask_cal] = lut2_vals[dEint[mask_cal]]

    return osm_array