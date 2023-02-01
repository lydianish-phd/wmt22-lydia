import sys
import argparse

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--linedir", type=str, help="the file containing the hypothesis line numbers", default='')
    parser.add_argument("-r", "--refdir", type=str, help="the file containing the reference translation", default='')
    parser.add_argument("-or", "--outrefdir", type=str, help="the file where we want to write the corrected reference translation", default='')
    parser.add_argument("-hp", "--hypdir", type=str, help="the file containing the hypothesis or system output", default='')
    parser.add_argument("-oh", "--outhypdir", type=str, help="the file where we want to write the corrected hypothesis or system output", default='')
    parser.add_argument("-dl", "--deflinedir", type=str, help="the file containing the hypothesis line numbers", default='')
    parser.add_argument("-size", "--size", type=int, help="the actual size of the data", default=3000)
    args = parser.parse_args()
    #parser.add_argument("-dl", "--deflinedir", type=str, help="the file containing the hypothesis line numbers", default='')
    return args


def readfiles(filename):
    #read the file into a list
    textcont = []
    with open(filename) as f:
        for line in f:
            textcont.append(line.strip())
    return textcont


def checkline(filelen, lines):
    missing = []
    lineids = []
    for i in range(0, filelen):
        lineind = 'H-'+str(i)
        lineids.append(lineind)
        if  lineind not in lines:
            missing.append(i)
    return missing, lineids

def getRest(reffile,missing):
    ref = []
    for i in range(0, len(reffile)):
        if i in missing:
            continue
        ref.append(reffile[i])
    return ref

def writeref(remain, outdir):
    with open(outdir, 'w') as f: 
        for line in remain:
            f.write(line.strip())
            f.write('\n')

def writehyp(outdir, lineids, lines, texts):
    index = 0
    with open(outdir, 'w') as f:
        for line in lineids:
            if line in lines:
                index = lines.index(line)
                #write the line to file
                f.write(texts[index].strip())
                f.write('\n')
                #index = index+1
def main():
    args = get_arguments()
    linedir = args.linedir # contains all the line numbers, we need this to identify the missing lines
    refdir = args.refdir # this is reference file, which we need to compute the bleu score
    outrefdir = args.outrefdir # this is output dir for the corrected reference file
    hypdir = args.hypdir # hypdir is the hypothesis dir, this is optional (we only do this for the 16k)
    outhypdir = args.outhypdir #this is output dir for the corrected hypothesis, this is optional(we only do this for the 16k)

    if linedir == '':
        print("Please provide the directory containing the line numbers \nStoping the process removing empty lines")
        sys.exit()
    else:
        lines = readfiles(linedir)

    if (refdir == '' and outrefdir!='') or (refdir != '' and outrefdir==''):
        print("Please provide the output directory for the reference file \nStoping the process removing empty lines")
        sys.exit()
    else:
        if (refdir == '' and outrefdir==''):
            pass
        else:
            reffile = readfiles(refdir)
            missing,_ = checkline(len(reffile), lines)
            remain = getRest(reffile, missing)
            writeref(remain, outrefdir)


    if (hypdir == '' and outhypdir!='') or (hypdir != '' and outhypdir==''):
        print("Please provide the output directory for the corrected hypothesis file \nStoping the process removing empty lines")
        sys.exit()
    else:
        if (hypdir == '' and outhypdir==''):
            pass
        else:
            #default line
            defline = readfiles(args.deflinedir)

            hypfile = readfiles(hypdir)
            #size = args.size
            #missing,lineinds = checkline(size, lines)
            #remain = getRest(hypfile, missing)
            writehyp(outhypdir,defline, lines, hypfile)

if __name__=='__main__':
    main()
