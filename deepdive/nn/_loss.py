
def BCELoss(yact,ypred):
    return -yact*ypred.log()-(1-yact)*(1-ypred).log()